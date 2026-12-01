"""Offline runtime attestation inside the configured worker environment."""
import argparse
from ..execution import implementation
from ..catalogue import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    atomic_json(args.output,implementation(args.recipe))
if __name__=='__main__':main()
