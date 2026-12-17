"""Can "Am I?"'s singer shape the converted voice? kNN-VC with the song's vocal in the matching.

Usage, with the Kokoro + kNN-VC bundle's Python, inside a network namespace with no interfaces:
  <bundle>/python/bin/python3 -I research/scripts/knnvc_song.py <bundle> <converted weights dir> <her ref dir> \
      <song 16k wav> <song shifted down 16k wav> <Kokoro 24k wav> <out dir> [alpha ...]
Also imported as a module by src/clawed_voice/neural.py and setup_features.py, for load(),
her_set(), song_set(), blend() and the rest.

The cheapest test that tells whether the song can help (suggested by a Fable second opinion,
2026-11-27): one sentence rendered
  1_her:        her lines only (the voice before this test);
  2_song:       the song only, as an extreme: if this doesn't sound like the singer even while
                sounding bad, no kNN-VC route gets there;
  3_blend_a:    per frame, (1 - a) x the mean of her 4 nearest frames + a x the mean of the song's
                4 nearest, with a = 0 where the frame looks unvoiced (zero-crossing rate) or where
                the song's neighbors are much farther than hers (distance ratio over 1.5), so
                consonants stay hers; one file per alpha;
  4_blend_down_a: the same with the song moved down 7 semitones first, so its frames sit at
                speaking pitch.
It also counts, for a plain mixed set (hers and the song's frames together), how many query
frames take any song frame among their 4 nearest, split by voiced and unvoiced; under about 5%
would mean plain mixing does nothing. Song frames are kept only where the vocal is within 30 dB
of its loud end (the separation's quiet bleed goes), and runs of near-identical frames (a held
note) are thinned so they don't win every vowel.
"""
import json
import os
import sys
import time
import types
import wave

UNVOICED_ZCR = 0.25
FAR_RATIO = 1.5


def read(path):
    import numpy as np
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768, w.getframerate()


def write(path, y, sr):
    import numpy as np
    pcm = (np.clip(y / max(np.abs(y).max(), 1e-9) * 0.89, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def load(bundle, weights, device="cpu"):
    """kNN-VC from the converted safetensors (no pickles), with torchaudio stubbed. device: where
    WavLM and HiFi-GAN run ("cuda" on a ROCm build too); feats() returns frames there."""
    sys.path.insert(0, os.path.join(bundle, "site"))
    sys.path.insert(0, os.path.join(bundle, "knnvc"))
    ta = types.ModuleType("torchaudio")
    ta.transforms = types.ModuleType("torchaudio.transforms")
    sys.modules["torchaudio"], sys.modules["torchaudio.transforms"] = ta, ta.transforms
    from safetensors.torch import load_file
    from hifigan.models import Generator
    from hifigan.utils import AttrDict
    from matcher import KNeighborsVC
    from wavlm.WavLM import WavLM, WavLMConfig
    wavlm = WavLM(WavLMConfig(json.load(open(os.path.join(weights, "wavlm_large_cfg.json")))))
    wavlm.load_state_dict(load_file(os.path.join(weights, "wavlm_large.safetensors")))
    h = AttrDict(json.load(open(os.path.join(bundle, "knnvc", "hifigan", "config_v1_wavlm.json"))))
    gen = Generator(h)
    gen.load_state_dict(load_file(os.path.join(weights, "knnvc_prematch_hifigan.safetensors")))
    gen.eval()
    gen.remove_weight_norm()
    return KNeighborsVC(wavlm.eval().to(device), gen.to(device), h, device=device)


def feats(knn, x):
    import numpy as np
    import torch
    return knn.get_features(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], vad_trigger_level=0)


def her_set(knn, ref_dir, cache=None):
    """WavLM features of every .wav under ref_dir (subfolders included), in name order. With
    cache, a safetensors file holding them: reused when it was made from the same file list,
    written otherwise (her 80 minutes take a few minutes to extract)."""
    import hashlib
    import torch
    names = sorted(os.path.relpath(os.path.join(d, f), ref_dir) for d, _, fs in os.walk(ref_dir) for f in fs if f.endswith(".wav"))
    key = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if cache and os.path.exists(cache):
        from safetensors import safe_open
        with safe_open(cache, framework="pt") as f:
            if f.metadata().get("files") == key:
                return f.get_tensor("feats")
    out = torch.concat([feats(knn, read(os.path.join(ref_dir, n))[0]).cpu() for n in names])
    if cache:
        from safetensors.torch import save_file
        save_file({"feats": out.contiguous()}, cache, metadata={"files": key, "count": str(len(names))})
    return out


def song_set(knn, path, cache=None):
    """(frames, loud frames, all frames) of a 16 kHz song vocal: 10 s chunks, loud frames only,
    a held note thinned (a frame within cosine 0.97 of the last kept one, under 5 frames on, goes).
    With cache, a safetensors file of the result, reused while the vocal's size and time stay."""
    import numpy as np
    import torch
    key = f"{os.path.getsize(path)}:{os.path.getmtime(path)}"
    if cache and os.path.exists(cache):
        from safetensors import safe_open
        with safe_open(cache, framework="pt") as f:
            meta = f.metadata()
            if meta.get("source") == key:
                return f.get_tensor("feats"), int(meta["loud"]), int(meta["all"])
    x, _ = read(path)
    f = torch.concat([feats(knn, x[i:i + 160000]).cpu() for i in range(0, len(x), 160000) if len(x[i:i + 160000]) > 3200])
    hop = 320
    db = 20 * np.log10(np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) + 1e-9 for i in range(len(f))]))
    keep = db > np.percentile(db, 95) - 30
    kept, last = [], None
    for i in np.flatnonzero(keep):
        v = f[i] / f[i].norm()
        if last is not None and float(v @ last) > 0.97 and len(kept) and i - kept[-1] < 5:
            continue
        kept.append(i)
        last = v
    if cache:
        from safetensors.torch import save_file
        save_file({"feats": f[kept].contiguous()}, cache, metadata={"source": key, "loud": str(int(keep.sum())), "all": str(len(f))})
    return f[kept], int(keep.sum()), len(f)


def voiced_frames(q16, n):
    import numpy as np
    zcr = np.array([np.mean(np.abs(np.diff(np.sign(q16[i * 320:(i + 1) * 320]))) > 0) for i in range(n)])
    return zcr < UNVOICED_ZCR


def nearest(query, pool, k=4, chunk=256, norms=None):
    """Mean of each query frame's k nearest pool frames (cosine), and their mean distance; the
    query goes through in chunks so the distance matrix stays small against a large pool.
    norms: the pool's frame norms, computed once (pool.norm(dim=-1)); with them the distance is
    one matrix product, half the time of matcher.fast_cosine_dist against her 239,073 frames, with
    the same 4 neighbors on every frame of the test sentence (2026-11-29). Runs on the pool's
    device; query, pool and norms must share it."""
    import torch
    from matcher import fast_cosine_dist
    means, dists = [], []
    qn = query / query.norm(dim=-1, keepdim=True) if norms is not None else None
    for i in range(0, len(query), chunk):
        if norms is None:
            best = fast_cosine_dist(query[i:i + chunk], pool, device=pool.device).topk(k=k, largest=False, dim=-1)
            d = best.values
        else:
            best = ((qn[i:i + chunk] @ pool.T) / norms[None]).topk(k=k, largest=True, dim=-1)
            d = 1 - best.values
        means.append(pool[best.indices].mean(dim=1))
        dists.append(d.mean(dim=1))
    return torch.concat(means), torch.concat(dists)


def blend(q, voiced, her, song, alpha, share=None, her_norms=None, song_norms=None):
    """Per frame (1 - a) x her 4 nearest + a x the song's, a = alpha on voiced frames whose song
    neighbors aren't much farther than hers, else 0. With share (a fraction of all frames), the
    voiced frames with the closest song neighbors relative to hers are blended until that share
    is reached, instead of the fixed distance ratio: with all 80 minutes of her, her neighbors sit
    closer and the ratio rule blended about half as many frames as in the renders picked by ear
    (2026-11-28). her_norms, song_norms: see nearest(). Returns (features, frames blended)."""
    import numpy as np
    import torch
    her_mean, her_d = nearest(q, her, norms=her_norms)
    s_mean, s_d = nearest(q, song, norms=song_norms)
    ratio = (s_d / her_d).cpu().numpy()
    if share is None:
        use = voiced & (ratio < FAR_RATIO)
    else:
        n = min(int(round(share * len(ratio))), int(voiced.sum()))
        order = np.argsort(np.where(voiced, ratio, np.inf))
        use = np.zeros(len(ratio), dtype=bool)
        use[order[:n]] = True
    w = torch.from_numpy(np.where(use, alpha, 0.0).astype(np.float32))[:, None].to(her_mean.device)
    return (1 - w) * her_mean + w * s_mean, int(use.sum())


def vocode(knn, f):
    return knn.vocode(f[None].to(knn.device)).cpu().squeeze().numpy()


def main(bundle, weights, ref_dir, song, song_down, query_wav, out, *alphas):
    alphas = [float(a) for a in alphas] or [0.3, 0.5]
    knn = load(bundle, weights)
    import numpy as np
    import torch
    from matcher import fast_cosine_dist
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    from clawed_voice import tone

    t0 = time.time()
    her = her_set(knn, ref_dir)
    song_f, song_loud, song_all = song_set(knn, song)
    down_f, _, _ = song_set(knn, song_down)
    print(f"sets: her {len(her)} frames; song {len(song_f)} kept of {song_loud} loud of {song_all}; "
          f"shifted song {len(down_f)}; {time.time() - t0:.0f} s", flush=True)

    src, sr = read(query_wav)
    q16 = tone.resample_fft(src, sr, 16000).astype(np.float32)
    q = feats(knn, q16)
    voiced = voiced_frames(q16, len(q))
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(query_wav))[0]
    write(os.path.join(out, f"{stem}_1_her.wav"), vocode(knn, nearest(q, her)[0]), 16000)
    write(os.path.join(out, f"{stem}_2_song.wav"), vocode(knn, nearest(q, song_f)[0]), 16000)
    report = {"voiced_frames": int(voiced.sum()), "frames": len(q)}
    for name, pool in (("blend", song_f), ("blend_down", down_f)):
        for a in alphas:
            f, used = blend(q, voiced, her, pool, a)
            report[f"{name}_frames_blended"] = used
            write(os.path.join(out, f"{stem}_{'3' if name == 'blend' else '4'}_{name}_{a:g}.wav"), vocode(knn, f), 16000)
    for name, pool in (("song", song_f), ("song_down", down_f)):
        mixed = torch.concat([her, pool])
        idx = fast_cosine_dist(q, mixed, device="cpu").topk(k=4, largest=False, dim=-1).indices.numpy()
        picks = (idx >= len(her)).any(axis=1)
        report[f"plain_mix_{name}_picks_voiced"] = round(float(picks[voiced].mean()), 3)
        report[f"plain_mix_{name}_picks_unvoiced"] = round(float(picks[~voiced].mean()), 3) if (~voiced).any() else None
    print(report, flush=True)
    with open(os.path.join(out, f"{stem}_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
