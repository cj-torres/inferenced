"""Run: python examples/embed.py PROFILE_ID 'some text' [--socket PATH]."""
import argparse
from system_inference.client import Client

p = argparse.ArgumentParser()
p.add_argument("profile_id")
p.add_argument("text")
p.add_argument("--socket", default="/run/system-inference/inference.sock")
args = p.parse_args()
with Client(args.socket) as client:
    with client.load(args.profile_id) as model:
        result = model.embed([args.text])
        print({"profile_id": result.profile_id, "dimension": result.dimension,
               "rows": len(result.vectors), "execution_id": result.execution_id})
