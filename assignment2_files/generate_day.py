"""Generate only the changing incident CSV, leaving the fixed city untouched."""
import argparse
from pathlib import Path
from incident_generator import generate_incidents, incidents_csv

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--day', type=int, default=0)
    p.add_argument('--split', choices=['training','validation','evaluation'], default='training')
    p.add_argument('--demand-scale', type=float, default=1.0)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8', newline='') as f:
        f.write(incidents_csv(generate_incidents(a.seed,a.day,a.split,a.demand_scale)))
