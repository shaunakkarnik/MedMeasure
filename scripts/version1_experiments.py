"""Run the V1 fixed-query ablation or the paired tumor/cyst prompt experiment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nibabel as nib
import numpy as np
from PIL import Image
import torch

from medmeasure.data import read_plan, rows, sha256, write_json, write_rows
from medmeasure.version1 import TargetMaskDecoder, segmentation_loss
from medmeasure.version1_data import (
    load_image, load_target, measure_prediction, processor_inputs, read_manifest, save_overlay,
    score_prediction, summarize_predictions, validate_manifests,
)
from scripts.version1 import load_model

LABELS = {'tumor': 2, 'cyst': 3}
CYST_PROMPT = 'Segment the renal cyst in this axial CT image.'
CONTEXTUAL_RUN = ROOT / 'results/v1-eval-6252813'


class FixedQueryDecoder(TargetMaskDecoder):
    def forward(self, maps, query, output_size):
        # On a zero input, the existing query LayerNorm returns its learned bias.
        # That bias is the shared tumor embedding, with the decoder parameter count unchanged.
        bias = self.query_projection[0].bias
        constant = bias.new_zeros((maps[0].shape[0], bias.numel()))
        return super().forward(maps, constant, output_size)


def make_decoder(vision_dim, language_dim, config, args):
    cls = FixedQueryDecoder if args.experiment == 'fixed-query' else TargetMaskDecoder
    return cls(vision_dim, language_dim, len(config['vision_layers']),
               config['decoder_dim'], config['attention_heads']).to(args.device)


def paired_rows(records, dataset_dir):
    """Find official axial rows with both target labels on the same plane."""
    by_mask = defaultdict(list)
    for row in records:
        by_mask[row['mask_file']].append(row)
    selected = set()
    for path, group in by_mask.items():
        mask = np.asanyarray(nib.load(dataset_dir / path).dataobj)
        for row in group:
            plane = mask[:, :, row['slice_idx']]
            if np.any(plane == LABELS['cyst']) and np.any(plane == LABELS['tumor']):
                selected.add(row['sample_id'])
    return [row for row in records if row['sample_id'] in selected]


def paired_targets(row, dataset_dir, volume):
    mask = nib.load(dataset_dir / row['mask_file'])
    if mask.shape != volume.shape or not np.allclose(mask.affine, volume.affine, atol=1e-5, rtol=0):
        raise ValueError(f"Image and mask grids differ for {row['sample_id']}")
    plane = np.asarray(mask.dataobj[:, :, row['slice_idx']])
    targets = {name: plane == label for name, label in LABELS.items()}
    if not all(target.any() for target in targets.values()):
        raise ValueError(f"Missing paired target for {row['sample_id']}")
    return targets


def paired_features(image, processor, features, prompts, device):
    maps, tumor = features(processor_inputs(processor, image, prompts['tumor'], device))
    _, cyst = features(processor_inputs(processor, image, prompts['cyst'], device))
    # Both decoder calls use the very same visual maps. Only the query changes.
    return maps, {'tumor': tumor, 'cyst': cyst}


def fixed_training_sample(cache, row, dataset_dir, processor, features, config, device):
    if cache is not None:
        maps, _, _, _, _, target = cache.read(row)
    else:
        image, _, volume = load_image(row, dataset_dir)
        maps, _ = features(processor_inputs(processor, image, config['question'], device))
        target = load_target(row, dataset_dir, volume)
    return maps, [(None, target)]


def cache_paired_training(records, dataset_dir, processor, features, prompts, device, tumor_cache=None):
    """Keep one set of CPU image maps and two prompt states per axial slice."""
    samples = {}
    for index, row in enumerate(records, 1):
        if tumor_cache is None:
            image, _, volume = load_image(row, dataset_dir)
            maps, queries = paired_features(image, processor, features, prompts, device)
        else:
            maps, tumor, _, image, _, _ = tumor_cache.read(row)
            volume = nib.load(dataset_dir / row['image_file'])
            _, cyst = features(processor_inputs(processor, image, prompts['cyst'], device))
            queries = {'tumor': tumor, 'cyst': cyst}
        targets = paired_targets(row, dataset_dir, volume)
        if not all(torch.isfinite(tensor).all() for tensor in [*maps, *queries.values()]):
            raise ValueError(f"Nonfinite features for {row['sample_id']}")
        samples[row['sample_id']] = ([tensor.cpu().contiguous() for tensor in maps], [
            (queries[name].cpu().clone(), targets[name]) for name in LABELS])
        if index == 1 or index % 50 == 0 or index == len(records):
            print(f'Cached paired features: {index}/{len(records)}', flush=True)
    return samples


def losses_for_slice(decoder, sample, device):
    maps, targets = sample
    losses = []
    for query, target in targets:
        reference = torch.from_numpy(target)[None, None].to(device=device, dtype=torch.float32)
        losses.append(segmentation_loss(decoder(maps, query, target.shape), reference))
    return torch.stack(losses).mean()


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def train(args, config, selected, decoder, sample, metadata, resume):
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=config['learning_rate'])
    rng = random.Random(config['seed'])
    start, best = 0, float('inf')
    history = []
    if resume:
        decoder.load_state_dict(resume['decoder'])
        optimizer.load_state_dict(resume['optimizer'])
        rng.setstate(resume['shuffle_state'])
        start, best = resume['epoch'], resume['best_validation_loss']
        history = resume['history']
        best_state = resume['best_state']
        write_rows(args.output / 'epochs.jsonl', history)
        save_checkpoint(args.output / 'last.pt', {**resume, 'metadata': metadata})
    for epoch in range(start + 1, args.epochs + 1):
        decoder.train()
        order = list(selected['train'])
        rng.shuffle(order)
        total = 0.
        for index, row in enumerate(order, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = losses_for_slice(decoder, sample(row), args.device)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss for {row['sample_id']}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.)
            optimizer.step()
            total += loss.item()
            if index == 1 or index % 50 == 0:
                print(f'Epoch {epoch}, row {index}/{len(order)}, loss {loss.item():.4f}', flush=True)
        decoder.eval()
        with torch.no_grad():
            validation_loss = mean(losses_for_slice(decoder, sample(row), args.device).item()
                                   for row in selected['validation'])
        if not np.isfinite(validation_loss):
            raise ValueError('Nonfinite validation loss')
        if validation_loss < best:
            best = validation_loss
            best_state = {'epoch': epoch, 'decoder': {
                key: value.detach().cpu().clone() for key, value in decoder.state_dict().items()}}
        report = {'epoch': epoch, 'train_loss': total / len(order),
                  'validation_loss': validation_loss}
        history.append(report)
        save_checkpoint(args.output / 'last.pt', {
            'metadata': metadata, 'epoch': epoch, 'decoder': decoder.state_dict(),
            'optimizer': optimizer.state_dict(), 'shuffle_state': rng.getstate(), 'history': history,
            'best_validation_loss': best, 'best_state': best_state})
        write_rows(args.output / 'epochs.jsonl', history)
        print(report, flush=True)
    save_checkpoint(args.output / 'best.pt', {**best_state, 'metadata': metadata})


def predicted_mask(decoder, maps, query, shape, threshold):
    logits = decoder(maps, query, shape)
    finite = bool(torch.isfinite(logits).all())
    mask = (logits.sigmoid()[0, 0].cpu().numpy() >= threshold if finite
            else np.zeros(shape, dtype=bool))
    return mask, finite


def fixed_result(row, image, spacing, volume, maps, decoder, dataset_dir, threshold):
    predicted, finite = predicted_mask(decoder, maps, None, (image.height, image.width), threshold)
    target = load_target(row, dataset_dir, volume)
    measurement = measure_prediction(predicted, spacing)
    if not finite:
        measurement['status'] = 'nonfinite_logits'
    return score_prediction(row, measurement, predicted, target), {'tumor': (predicted, target)}


def dice(prediction, reference):
    pixels = prediction.sum() + reference.sum()
    return float(2 * (prediction & reference).sum() / pixels) if pixels else 1.


def prompt_result(row, image, volume, processor, features, decoder, dataset_dir, prompts, args, threshold):
    maps, queries = paired_features(image, processor, features, prompts, args.device)
    outputs = {name: predicted_mask(decoder, maps, query, (image.height, image.width), threshold)
               for name, query in queries.items()}
    references = paired_targets(row, dataset_dir, volume)
    scores = {name: {target: dice(mask, reference) for target, reference in references.items()}
              for name, (mask, _) in outputs.items()}
    preferred = {'tumor': scores['tumor']['tumor'] > scores['tumor']['cyst'],
                 'cyst': scores['cyst']['cyst'] > scores['cyst']['tumor']}
    result = {'sample_id': row['sample_id'], 'case_id': row['case_id'],
              'slice_idx': row['slice_idx'], 'dice': scores, 'requested_target_preferred': preferred,
              'both_targets_preferred': all(preferred.values()),
              'mask_changed': not np.array_equal(outputs['tumor'][0], outputs['cyst'][0]),
              'empty_predictions': {name: not bool(mask.any()) for name, (mask, _) in outputs.items()},
              'finite_logits': {name: finite for name, (_, finite) in outputs.items()}}
    return result, {name: (outputs[name][0], references[name]) for name in LABELS}


def prompt_summary(results):
    by_case = defaultdict(list)
    for row in results:
        by_case[row['case_id']].append(row['both_targets_preferred'])
    return {'slices': len(results), 'patients': len(by_case),
            'both_targets_preferred_fraction': mean(r['both_targets_preferred'] for r in results),
            'both_targets_preferred_patient_macro_fraction': mean(mean(group) for group in by_case.values()),
            'any_mask_change_fraction': mean(r['mask_changed'] for r in results),
            'dice_mean': {prompt: {target: mean(r['dice'][prompt][target] for r in results)
                                   for target in LABELS} for prompt in LABELS},
            'empty_predictions': {name: sum(r['empty_predictions'][name] for r in results)
                                  for name in LABELS},
            'nonfinite_predictions': {name: sum(not r['finite_logits'][name] for r in results)
                                      for name in LABELS}}


def fixed_summary(results, selected, diagnostic_ids, metadata, reference_dir):
    summary = {}
    reference = None
    if reference_dir:
        run_path = reference_dir / 'run.json'
        run = json.loads(run_path.read_text())
        for key in ('pin', 'config', 'manifest_sha256', 'dtype'):
            if run[key] != metadata[key]:
                raise ValueError(f'Contextual V1 reference differs in {key}')
        records = read_manifest(reference_dir / 'predictions.jsonl')
        reference = {row['sample_id']: row for row in records}
        if set(reference) != {row['sample_id'] for row in selected}:
            raise ValueError('Contextual V1 prediction IDs differ from the full test manifest')
        for row in results:
            saved = reference[row['sample_id']]
            if (saved['case_id'] != row['case_id'] or saved['reference'] != row['reference']
                    or saved['planner_reference'] != row['planner_reference']):
                raise ValueError(f"Contextual V1 target differs for {row['sample_id']}")
        summary['contextual_reference'] = {
            'path': str(reference_dir), 'run_sha256': sha256(run_path),
            'predictions_sha256': sha256(reference_dir / 'predictions.jsonl')}
    groups = {'all': selected}
    if diagnostic_ids:
        groups['legacy_disjoint'] = [r for r in selected if r['sample_id'] in diagnostic_ids]
    summary['groups'] = {}
    by_id = {row['sample_id']: row for row in results}
    for name, records in groups.items():
        current = [by_id[row['sample_id']] for row in records]
        group = {'fixed_query': summarize_predictions(current, records)}
        if reference is not None:
            contextual = [reference[row['sample_id']] for row in records]
            group['contextual_query'] = summarize_predictions(contextual, records)
            common = [(a, b) for a, b in zip(current, contextual) if a['status'] == b['status'] == 'success']
            group['common_success_count'] = len(common)
            group['common_success_errors'] = {
                method: {metric: mean(pair[index][metric] for pair in common) if common else None
                         for metric in ('mae_mm', 'mre')}
                for index, method in enumerate(('fixed_query', 'contextual_query'))}
            rate = 'below_10_percent_fraction_all_rows'
            group['fixed_minus_contextual_below_10_percentage_points'] = 100 * (
                group['fixed_query'][rate] - group['contextual_query'][rate])
        summary['groups'][name] = group
    return summary


@torch.no_grad()
def evaluate(args, config, pin, prompts, selected, dataset_dir, diagnostic_ids, metadata, checkpoint):
    # Match the original feature extractor and decoder initialization, including its seed order.
    processor, features, original = load_model(config, pin, args)
    decoder = (original if args.experiment == 'prompt-swap' else
               fixed_decoder_from_original(original, config, args))
    decoder.load_state_dict(checkpoint['decoder'])
    decoder.eval()
    del original
    overlays = args.output / 'overlays'
    overlays.mkdir()
    mask_dir = args.output / 'masks'
    mask_dir.mkdir()
    results = []
    with (args.output / 'predictions.jsonl').open('w') as stream:
        for index, row in enumerate(selected, 1):
            image, spacing, volume = load_image(row, dataset_dir)
            if args.experiment == 'fixed-query':
                maps, _ = features(processor_inputs(processor, image, config['question'], args.device))
                result, masks = fixed_result(row, image, spacing, volume, maps, decoder,
                                             dataset_dir, config['threshold'])
            else:
                result, masks = prompt_result(row, image, volume, processor, features, decoder,
                                             dataset_dir, prompts, args, config['threshold'])
            result['mask_files'] = {}
            for name, (predicted, target) in masks.items():
                filename = f"{row['case_id']}_{row['slice_idx']}_{name}.png"
                Image.fromarray(predicted.astype(np.uint8) * 255).save(mask_dir / filename)
                result['mask_files'][name] = 'masks/' + filename
                if index <= args.overlays:
                    save_overlay(overlays / filename, image, predicted, target)
            results.append(result)
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            if index == 1 or index % 25 == 0 or index == len(selected):
                stream.flush()
                print(f'Evaluated {index}/{len(selected)}', flush=True)
    if args.experiment == 'fixed-query':
        reference = args.reference if not args.limit and metadata['training_epochs'] == 10 else None
        summary = fixed_summary(results, selected, diagnostic_ids, metadata, reference)
    else:
        summary = {'all': prompt_summary(results)}
        diagnostic = [row for row in results if row['sample_id'] in diagnostic_ids]
        if diagnostic:
            summary['legacy_disjoint'] = prompt_summary(diagnostic)
    summary.update({'experiment': args.experiment, 'smoke': bool(args.limit),
                    'checkpoint_epoch': checkpoint['epoch'], 'training_epochs': metadata['training_epochs']})
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def fixed_decoder_from_original(original, config, args):
    vision_dim = original.projections[0][0].in_channels
    language_dim = original.query_projection[1].in_features
    decoder = make_decoder(vision_dim, language_dim, config, args)
    decoder.load_state_dict(original.state_dict())
    return decoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('fixed-query', 'prompt-swap'))
    for name in ('data-root', 'manifests', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--feature-cache', type=Path, help='Existing V1 tumor cache for training')
    parser.add_argument('--checkpoint', type=Path, help='Evaluate a saved experiment checkpoint only')
    parser.add_argument('--resume', type=Path, help='Resume training from last.pt in a new run directory')
    parser.add_argument('--reference', type=Path, default=CONTEXTUAL_RUN,
                        help='Original contextual-query V1 run directory')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--limit', type=int, default=0, help='Smoke run, limiting slices per split')
    parser.add_argument('--overlays', type=int, default=8)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or min(args.limit, args.overlays) < 0:
        parser.error('Epochs must be positive and limits nonnegative')
    if args.feature_cache and args.checkpoint:
        parser.error('--feature-cache is for training')
    if args.checkpoint and args.resume:
        parser.error('Use either --checkpoint or --resume')
    return args


def main():
    args = parse_args()
    config = json.loads((ROOT / 'configs/version1-kits23.json').read_text())
    pin = json.loads((ROOT / 'configs/kits23-pilot.json').read_text())
    prompts = {'tumor': config['question'], 'cyst': CYST_PROMPT}
    manifests = {name: read_manifest(args.manifests / f'{name}.jsonl')
                 for name in ('train', 'validation', 'test')}
    plan = args.data_root / 'metadata/benchmark_plan_biometry_v1.4.0.json.gz'
    case_splits = validate_manifests(manifests, plan, pin)
    if manifests['test'] != rows(read_plan(plan), 'test'):
        raise ValueError('Expected the complete ordered official test selection')
    diagnostic_ids = set()
    if not args.limit:
        diagnostic_ids = {r['sample_id'] for r in read_manifest(args.manifests / 'test_legacy_disjoint.jsonl')}
        if not diagnostic_ids <= {r['sample_id'] for r in manifests['test']}:
            raise ValueError('Historical-disjoint rows must be part of the official test')
    dataset_dir = args.data_root / 'Datasets/KiTS23'
    selected = (manifests if args.experiment == 'fixed-query' else
                {split: paired_rows(records, dataset_dir) for split, records in manifests.items()})
    if args.limit:
        selected = {split: records[:args.limit] for split, records in selected.items()}
    if not all(selected.values()):
        raise ValueError('Every split must have at least one selected slice')
    print({split: {'slices': len(records), 'patients': len({r['case_id'] for r in records})}
           for split, records in selected.items()}, flush=True)
    torch.manual_seed(config['seed'])
    metadata = {'experiment': args.experiment, 'config': config, 'pin': pin,
                'prompts': prompts if args.experiment == 'prompt-swap' else None,
                'manifest_sha256': {name: sha256(args.manifests / f'{name}.jsonl') for name in manifests},
                'case_splits': case_splits, 'dtype': args.dtype, 'torch': str(torch.__version__),
                'source_sha256': {name: sha256(ROOT / name) for name in
                    ('scripts/version1_experiments.py', 'scripts/version1.py', 'medmeasure/version1.py',
                     'medmeasure/version1_data.py', 'medmeasure/version1_cache.py',
                     'medmeasure/geometry.py', 'requirements-v1.txt')},
                'selected_ids': {name: [r['sample_id'] for r in records] for name, records in selected.items()},
                'limit': args.limit, 'training_epochs': args.epochs,
                'reference_note': 'The released backbone may have seen some official test patients.'}
    checkpoint_path = args.checkpoint or args.resume
    saved_checkpoint = None
    if checkpoint_path:
        saved_checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        saved = saved_checkpoint['metadata']
        for key in ('experiment', 'config', 'pin', 'prompts', 'manifest_sha256', 'case_splits',
                    'dtype', 'selected_ids', 'source_sha256'):
            if metadata[key] != saved[key]:
                raise ValueError(f'Experiment checkpoint differs in {key}')
        if args.checkpoint:
            last = torch.load(args.checkpoint.parent / 'last.pt', map_location='cpu', weights_only=True)
            if last['metadata'] != saved or last['epoch'] != saved['training_epochs']:
                raise ValueError('Evaluation requires the best checkpoint from a completed training run')
            if last['best_state']['epoch'] != saved_checkpoint['epoch']:
                raise ValueError('Use best.pt from the completed experiment run')
            metadata = {**saved, 'checkpoint_sha256': sha256(args.checkpoint)}
        elif args.epochs < saved_checkpoint['epoch']:
            raise ValueError('--epochs is the total budget and cannot precede the saved epoch')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.checkpoint:
        checkpoint = saved_checkpoint
    else:
        checkpoint = train_experiment(args, config, pin, manifests, selected, dataset_dir,
                                      prompts, metadata, saved_checkpoint)
        metadata['checkpoint_sha256'] = sha256(args.output / 'best.pt')
    write_json(args.output / 'run.json', metadata)
    write_rows(args.output / 'selected_test_rows.jsonl', selected['test'])
    evaluate(args, config, pin, prompts, selected['test'], dataset_dir, diagnostic_ids, metadata, checkpoint)


def train_experiment(args, config, pin, manifests, selected, dataset_dir, prompts, metadata, resume):
    cache = None
    if args.feature_cache:
        from medmeasure.version1_cache import FeatureCache, contract
        cache = FeatureCache(args.feature_cache, contract(config, pin, manifests, args.data_root, args.dtype))
        metadata['feature_cache_contract_sha256'] = cache.identity
    if cache is not None and args.experiment == 'fixed-query':
        dimensions = cache.complete['dimensions']
        decoder = make_decoder(dimensions['vision_dim'], dimensions['language_dim'], config, args)
        processor = features = None
    else:
        processor, features, decoder = load_model(config, pin, args)
        if args.experiment == 'fixed-query':
            decoder = fixed_decoder_from_original(decoder, config, args)
    if resume and resume['metadata'].get('feature_cache_contract_sha256') != metadata.get(
            'feature_cache_contract_sha256'):
        raise ValueError('Resume requires the original training feature source')
    write_json(args.output / 'run.json', metadata)
    if args.experiment == 'prompt-swap':
        if cache is not None:
            print('Reusing V1 tumor features for paired training and validation.', flush=True)
        samples = cache_paired_training(selected['train'] + selected['validation'], dataset_dir,
                                        processor, features, prompts, args.device, tumor_cache=cache)
        del features, processor

        def sample(row):
            return samples[row['sample_id']]
    else:
        def sample(row):
            return fixed_training_sample(cache, row, dataset_dir, processor, features, config, args.device)
    train(args, config, selected, decoder, sample, metadata, resume)
    return torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)


if __name__ == '__main__':
    main()
