"""Kokoro-82M's PyTorch model with its durations and pitch exposed, without transformers or the
Hugging Face hub.

Not a script: imported by src/clawed_voice/neural.py and the quarantine workloads in tools/quarantine/.

synthesize() below runs the same steps as KModel.forward_with_tokens in hexgrad/kokoro
(kokoro/model.py at commit dfb907a, Copyright hexgrad, Apache License 2.0,
https://github.com/hexgrad/kokoro), split in two so a caller can change the per-token durations
before the alignment is built, and the pitch curve before the decoder runs. That sequence is a
derivative of Apache-2.0 code, so it carries that license, not the project's 0BSD, and it lives
in research/ rather than the shipped src/. Kokoro's own files are loaded from a local copy at run
time and are not part of this repository.

What it replaces, so no download path or extra library exists:
- transformers' AlbertConfig and AlbertModel: src/clawed_voice/albert.py;
- huggingface_hub.hf_hub_download: a stand-in that refuses (local config and weights only);
- loguru's logger: a silent one; and custom_stft.py's unused `from attr import attr`.
"""
import os
import sys
import types


class _QuietLogger:
    def __getattr__(self, name):
        return lambda *a, **k: None


def install_stubs(src_dir):
    """Stand-ins for the four packages Kokoro's code imports and this project doesn't install."""
    sys.path.insert(0, src_dir)
    from clawed_voice import albert
    tf = types.ModuleType("transformers")
    tf.AlbertConfig, tf.AlbertModel = albert.AlbertConfig, albert.AlbertModel
    hub = types.ModuleType("huggingface_hub")

    def hf_hub_download(*args, **kwargs):
        raise RuntimeError("downloads are disabled; pass a local config and weights")

    hub.hf_hub_download = hf_hub_download
    lg = types.ModuleType("loguru")
    lg.logger = _QuietLogger()
    at = types.ModuleType("attr")
    at.attr = None
    sys.modules.update({"transformers": tf, "huggingface_hub": hub, "loguru": lg, "attr": at})


def import_kmodel(code_dir):
    """Kokoro's KModel from its model.py, without running its package __init__ (which imports
    the text pipeline and, through it, espeak)."""
    pkg = types.ModuleType("kokoro")
    pkg.__path__ = [os.path.abspath(code_dir)]
    sys.modules["kokoro"] = pkg
    from kokoro.model import KModel
    return KModel


def strip(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def _is_unset_adain_norm(name, tensor):
    """The one kind of weight Kokoro's checkpoint leaves out: the scale and shift of the instance
    norms inside its AdaIN blocks (".norm1.norm.weight" and the like). Kokoro's loader retries
    with strict=False, so in the original model, and in its ONNX export, they keep their initial
    values, scale 1 and shift 0. Accepted only if they still hold exactly those values."""
    import torch
    if not (".norm" in name and name.endswith((".norm.weight", ".norm.bias"))):
        return False
    return bool(torch.all(tensor == (1.0 if name.endswith("weight") else 0.0)))


def build(code_dir, config, weights):
    """KModel with its weights loaded and checked: every name in the file must land, and the
    only names allowed missing are the AdaIN norm parameters above, at their initial values
    (Kokoro's own loader would skip any other mismatch silently). weights: a .safetensors file
    from the quarantine run, or the original .pth, which is a pickle and is only ever given
    inside the VM. Returns (model, {submodule: state dict as in the file, "module." removed})."""
    import torch
    KModel = import_kmodel(code_dir)
    if weights.endswith(".safetensors"):
        from safetensors.torch import load_file
        nested = {}
        for k, v in load_file(weights).items():
            top, rest = k.split(".", 1)
            nested.setdefault(top, {})[rest] = v
    else:
        nested = {k: strip(sd) for k, sd in torch.load(weights, map_location="cpu", weights_only=True).items()}
    as_shipped = {k: {"module." + n: v for n, v in sd.items()} for k, sd in nested.items()}
    real_load = torch.load
    torch.load = lambda *a, **k: as_shipped      # KModel.__init__ loads what the .pth holds, not from disk
    try:
        model = KModel(repo_id="hexgrad/Kokoro-82M", config=config, model=weights)
    finally:
        torch.load = real_load
    model.unset_norms = {}
    for key, sd in nested.items():
        module = getattr(model, key)
        result = module.load_state_dict(sd, strict=False)
        own = module.state_dict()
        bad = [n for n in result.missing_keys if not _is_unset_adain_norm(n, own[n])]
        if result.unexpected_keys or bad:
            raise RuntimeError(f"{key}: unexpected {result.unexpected_keys[:5]}, missing {bad[:5]}")
        if result.missing_keys:
            model.unset_norms[key] = list(result.missing_keys)
    return model.eval(), nested


def place_decoder(model, device):
    """Kokoro's decoder on `device` ("cpu" or a GPU), all but its harmonic source: the sine
    generator with its random start phase and noise (istftnet.py's SourceModuleHnNSF) and the STFT
    of what it makes stay on the CPU. That source sums the phase of every 24 kHz sample, and a GPU
    sums in another order and draws other random numbers for the same seed; with it on the CPU,
    the GPU gets the CPU path's source exactly and only the convolutions run there. Call again
    with "cpu" to undo."""
    import copy
    import torch
    gen = model.decoder.generator
    OnCPU = _on_cpu_class()
    if isinstance(gen.m_source, OnCPU):                   # placed before: back to plain modules
        gen.m_source = gen.m_source.inner
        gen.__dict__.pop("_cpu_stft", None)
        gen.stft.__dict__.pop("transform", None)
    model.decoder.to(device)
    if torch.device(device).type == "cpu":
        return
    gen.m_source = OnCPU(copy.deepcopy(gen.m_source).to("cpu"))
    cpu_stft = copy.deepcopy(gen.stft).to("cpu")
    gen.__dict__["_cpu_stft"] = cpu_stft
    gen.stft.transform = lambda x: tuple(t.to(x.device) for t in cpu_stft.transform(x.cpu()))


_ON_CPU = []


def _on_cpu_class():
    """OnCPU, made on first use so importing this file doesn't import torch."""
    if not _ON_CPU:
        import torch

        class OnCPU(torch.nn.Module):
            """A module kept on the CPU inside a model on a GPU: inputs come over, outputs go back."""

            def __init__(self, inner):
                super().__init__()
                self.__dict__["inner"] = inner             # not a child, so model.to() leaves it be

            def forward(self, x):
                return tuple(t.to(x.device) for t in self.inner(x.cpu()))
        _ON_CPU.append(OnCPU)
    return _ON_CPU[0]


def synthesize(model, ids, ref_s, speed=1.0, edit_durations=None, edit_f0=None):
    """(audio, durations, f0) for token ids (without the edge pads). durations: frames per input
    token, pads included, each frame 600 samples at 24 kHz (25 ms). edit_durations(durations,
    raw) and edit_f0(f0, durations) may return changed copies; raw is the unrounded prediction.
    Same steps as KModel.forward_with_tokens (Apache-2.0, see the module docstring).
    Everything up to the decoder runs on the CPU, so durations and pitch are the CPU's exactly;
    with the decoder placed on a GPU (place_decoder), its inputs follow it there and the audio
    comes back on the CPU."""
    import torch
    with torch.no_grad():
        input_ids = torch.LongTensor([[0, *ids, 0]])
        n = input_ids.shape[-1]
        input_lengths = torch.full((1,), n, dtype=torch.long)
        text_mask = torch.gt(torch.arange(n).unsqueeze(0) + 1, input_lengths.unsqueeze(1))
        bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        raw = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1) / speed
        durations = torch.round(raw).clamp(min=1).long().squeeze()
        if edit_durations is not None:
            durations = edit_durations(durations.clone(), raw.squeeze().clone()).long().clamp(min=1)
        indices = torch.repeat_interleave(torch.arange(n), durations)
        aln = torch.zeros((n, indices.shape[0]))
        aln[indices, torch.arange(indices.shape[0])] = 1
        aln = aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ aln
        f0, noise = model.predictor.F0Ntrain(en, s)
        if edit_f0 is not None:
            f0 = edit_f0(f0.clone(), durations)
        t_en = model.text_encoder(input_ids, input_lengths, text_mask)
        dev = next(model.decoder.parameters()).device
        if dev.type == "cpu":
            audio = model.decoder(t_en @ aln, f0, noise, ref_s[:, :128]).squeeze()
        else:
            audio = model.decoder((t_en @ aln).to(dev), f0.to(dev), noise.to(dev), ref_s[:, :128].to(dev)).squeeze().cpu()
    return audio, durations, f0
