"""Frozen imitation ensemble. No executable, external teacher, or rollout at inference."""
from pathlib import Path
import argparse
import hashlib
import json

import torch

from training_workers import Actor
from training_model import tensor_batch
from frozen_board import controller, export_expert
from v2_model import V2, greedy
from pure_encoding import LEAN_STATE
from pure_item_scope import SCOPE_VERSION
from pure_relations import FINGERPRINT
import candidate_economics
import rent_features

FORMAT = "rentzero-v2.4-joint-99800-v1"
BUNDLE = Path(__file__).resolve().parents[1]/'training-artifacts'/'v84-99800'/'joint.pt'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def export(menu, control, base, board, output):
    source = {'base': base, 'menu': menu, 'control': control}
    checkpoints = {key: load(path) for key, path in source.items()}
    original = checkpoints['base']
    if original['update'] != 11750:
        raise ValueError("Expected V2.4 u11750 control policy")
    for key in ('menu', 'control'):
        ck = checkpoints[key]
        if (ck['mode'] != key or ck['update'] != 11750 or ck['spec'] != original['spec']
                or ck['config']['schema'] != original['config']['schema']
                or ck['config']['env'] != original['config']['env']):
            raise ValueError(f"Incompatible {key} checkpoint")
    if checkpoints['control']['seen'] != 2155076 or checkpoints['menu']['seen'] != 11561806:
        raise ValueError('Expected completed 1800 series weights')
    config = original['config']['env'].copy()
    meta, config['_board_weights'] = export_expert(board)
    if meta != config['board_specialist']:
        raise ValueError('Wrong frozen board expert')
    config['native_hotspots'] = False
    blob = dict(format=FORMAT, update=99800, base_update=11750, control_games=89900,
                source_sha256={key: sha(path) for key, path in source.items()},
                config=config, spec=original['spec'], schema_sha256=original['config']['schema'],
                policies={key: ck['net'] for key, ck in checkpoints.items()})
    Joint(blob)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, output)
    print(output, output.stat().st_size, sha(output))


def kind(labels):
    if any(x.startswith('pick:') for x in labels):
        return 'menu'
    if 'spin' in labels and any(x.startswith('remove:') for x in labels):
        if all(x == 'spin' or x.startswith('remove:') for x in labels):
            return 'control'
        return 'mixed'
    return 'base'


class Joint:
    def __init__(self, blob, device='cpu'):
        if blob.get('format') != FORMAT or blob['update'] != 99800:
            raise ValueError('Expected RentZero joint 99,800')
        self.config = cfg = blob['config']
        model = cfg['model']
        if (not cfg['disable_item_toggles'] or model['state_profile'] != LEAN_STATE
                or model['item_control_scope'] != SCOPE_VERSION or model['relation_sha256'] != FINGERPRINT
                or model['economic_sha256'] != candidate_economics.FINGERPRINT
                or model['rent_budget'] != rent_features.VERSION):
            raise ValueError('Wrong feature configuration')
        self.encoder = Actor(0, cfg).encoder
        if blob['schema_sha256'] != self.encoder.fingerprint:
            raise ValueError('Wrong V2 state vocabulary')
        self.device = device
        self.board = controller(cfg)
        self.models = {}
        for name in ('menu', 'base', 'control'):
            net = V2.from_spec(self.encoder, blob['spec'])
            net.load_state_dict(blob['policies'][name], strict=True)
            self.models[name] = net.to(device).requires_grad_(False).eval()

    @torch.inference_mode()
    def decide(self, states, *, probabilities=False):
        """Return (index, legacy critic, probability vector or None, route) in input order."""
        groups = {'menu': [], 'base': [], 'control': []}
        answers = [None]*len(states)
        for i, state in enumerate(states):
            labels = state['action_labels']
            if not labels or any(a.startswith('toggle:') for a in labels):
                raise ValueError('Expected nonempty action list with toggles masked')
            name = kind(labels)
            groups['base' if name == 'mixed' else name].append(i)
        for name in ('menu', 'base', 'control'):
            ids = groups[name]
            if not ids:
                continue
            net = self.models[name]
            batch = tensor_batch(self.encoder, [states[i] for i in ids], self.device)
            if name == 'control':
                codes = batch['action_kinds']
                kinds = self.encoder.action_kinds
                batch['action_mask'] &= (codes == kinds['spin']) | (codes == kinds['remove'])
            scores, v, _ = net(batch)
            chosen = greedy(net, scores, batch)
            data = torch.cat([chosen[:,None].float(), v[:,:1].sigmoid()], 1).cpu().tolist()
            probs = scores.softmax(1).cpu().tolist() if probabilities else None
            for j, (i, (ix, old)) in enumerate(zip(ids, data, strict=True)):
                labels = states[i]['action_labels']
                action = labels[int(ix)]
                vec = probs[j][:len(labels)] if probabilities else None
                if name == 'base' and kind(labels) == 'mixed' and (
                        action == 'spin' or action.startswith('remove:')):
                    groups['control'].append(i)
                if name == 'control' and answers[i] is not None and probabilities:
                    # Keep the original use mass. Redistribute only the spin/remove branch.
                    prev = answers[i][2]
                    allowed = [a == 'spin' or a.startswith('remove:') for a in labels]
                    mass = sum(p for p, flag in zip(prev, allowed) if flag)
                    vec = [p*mass if flag else q for p, q, flag in zip(vec, prev, allowed)]
                answers[i] = int(ix), old, vec, name
        return answers


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export completed 99,800-game imitation policy')
    for name in ('menu', 'control', 'base', 'board'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--output', type=Path, default=BUNDLE)
    export(**vars(parser.parse_args()))
