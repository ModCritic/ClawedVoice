"""Her features: WavLM over every line of her set, cached where the voice reads them. Run by
setup_voice.py's features stage under the voice's own Python, inside `unshare --net`.

Usage: setup_features.py <root>

Loads kNN-VC from <root>/app/knnvc (its code) and <root>/models/knnvc (the converted weights), then
writes <root>/knnvc-ref/her_feats.safetensors (research/scripts/knnvc_song.py her_set): her 911
lines' frames, keyed to the list of files, so a changed set is noticed. On the CPU, a few minutes.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def main(root):
    sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
    import knnvc_song as ks
    knn = ks.load(os.path.join(root, "app"), os.path.join(root, "models", "knnvc"), device="cpu")
    ref = os.path.join(root, "knnvc-ref")
    her = ks.her_set(knn, ref, cache=os.path.join(ref, "her_feats.safetensors"))
    print(f"features: {len(her)} frames of hers in {ref}/her_feats.safetensors", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
