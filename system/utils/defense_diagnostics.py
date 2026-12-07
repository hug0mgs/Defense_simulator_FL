"""Registro observacional: os rótulos de ataque não são fornecidos à defesa."""

import csv
from utils.experiment_paths import prepare_output_directory


FIELDS = ('round', 'attack_round', 'client_id', 'is_malicious', 'attack_active',
          'num_parameters', 'selected', 'discarded_coordinates', 'median_coordinates', 'clip_factor')


def initialize_diagnostics(args):
    if not getattr(args, 'diagnostics', False):
        return None
    path = prepare_output_directory(args) / 'defense_diagnostics.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        csv.DictWriter(stream, fieldnames=FIELDS).writeheader()
    return path


def record_defense_diagnostics(path, args, attack_round, uploaded_ids, diagnostics):
    """Uma linha por upload, na ordem usada pela agregação; ausentes não entram."""
    rows = []
    for position, client_id in enumerate(uploaded_ids):
        malicious = args.attack_type != 'none' and client_id < int(args.num_clients * args.malicious_ratio)
        active = malicious and args.attack_start_round <= attack_round <= args.attack_end_round
        row = dict(round=attack_round + 1, attack_round=attack_round, client_id=int(client_id),
                   is_malicious=int(malicious), attack_active=int(active),
                   num_parameters=int(diagnostics['num_parameters']))
        for field in FIELDS[6:]:
            if field in diagnostics:
                value = diagnostics[field][position]
                row[field] = int(value) if isinstance(value, bool) else value
        rows.append(row)
    with path.open('a', newline='', encoding='utf-8') as stream:
        csv.DictWriter(stream, fieldnames=FIELDS).writerows(rows)
