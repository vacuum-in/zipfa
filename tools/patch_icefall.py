#!/usr/bin/env python3
"""Apply the zipfa changes to an icefall checkout (pinned commit d7c83d52).

Usage: python tools/patch_icefall.py /path/to/icefall
Every edit asserts that its anchor text occurs exactly the expected number of
times, so the script fails loudly instead of patching the wrong place.
Running it twice is safe: a file that already holds the marker is skipped.
"""
import shutil
import sys
from pathlib import Path

MARK = "# zipfa-patched\n"


def edit(path: Path, pairs):
    s = path.read_text(encoding="utf8")
    if s.endswith(MARK):
        print(f"skip (already patched): {path.name}")
        return
    for old, new, count in pairs:
        found = s.count(old)
        assert found == count, f"{path.name}: expected {count}x, found {found}x: {old!r}"
        s = s.replace(old, new)
    path.write_text(s.rstrip("\n") + "\n" + MARK, encoding="utf8")
    print(f"patched: {path.name}")


def main():
    root = Path(sys.argv[1])
    zdir = root / "egs/librispeech/ASR/zipformer"
    assert zdir.is_dir(), zdir
    shutil.copyfile(Path(__file__).parent.parent / "icefall_extra/ctc_priors.py", zdir / "ctc_priors.py")

    # 1. zipformer.py: allow output_downsampling_factor == 1 (20 ms frames)
    edit(zdir / "zipformer.py", [
        ("assert self.output_downsampling_factor == 2, self.output_downsampling_factor",
         "ds = self.output_downsampling_factor", 1),
        ("assert self.output_downsampling_factor == 2",
         "ds = self.output_downsampling_factor", 1),
        ("(x_lens + 1) // 2", "(x_lens + ds - 1) // ds", 4),
    ])

    # 2. model.py: label priors inside the CTC losses
    edit(zdir / "model.py", [
        ("from encoder_interface import EncoderInterface\n",
         "from ctc_priors import CtcPriors\nfrom encoder_interface import EncoderInterface\n", 1),
        ("        use_attention_decoder: bool = False,\n    ):",
         "        use_attention_decoder: bool = False,\n        ctc_prior_scale: float = 0.0,\n    ):", 1),
        ("                nn.LogSoftmax(dim=-1),\n            )\n",
         "                nn.LogSoftmax(dim=-1),\n            )\n"
         "            self.ctc_priors = CtcPriors(vocab_size, ctc_prior_scale)\n", 1),
        ("        ctc_output = self.ctc_output(encoder_out)  # (N, T, C)\n",
         "        ctc_output = self.ctc_output(encoder_out)  # (N, T, C)\n"
         "        if self.training:\n"
         "            self.ctc_priors.accumulate(ctc_output, encoder_out_lens)\n", 1),
        ("        ctc_output = self.ctc_output(encoder_out)  # (2 * N, T, C)\n",
         "        ctc_output = self.ctc_output(encoder_out)  # (2 * N, T, C)\n"
         "        if self.training:\n"
         "            self.ctc_priors.accumulate(ctc_output, encoder_out_lens)\n", 1),
        ("            log_probs=ctc_output.permute(1, 0, 2),  # (T, N, C)\n",
         "            log_probs=self.ctc_priors.adjust(ctc_output).permute(1, 0, 2),  # (T, N, C)\n", 1),
        ("            log_probs=ctc_output.permute(1, 0, 2),  # (T, 2 * N, C)\n",
         "            log_probs=self.ctc_priors.adjust(ctc_output).permute(1, 0, 2),  # (T, 2 * N, C)\n", 1),
        # int64 targets keep F.ctc_loss off the cuDNN path. With int32 CPU targets and every
        # target <= 256 tokens, torch 2.15 + cuDNN 9.26 returns the right loss but a wrong
        # gradient (~30x too large, non-zero on padded frames), which diverges training on
        # short-utterance corpora (PROGRESS.md, Task 11; tests/test_ctc_cudnn.py).
        ("            targets=targets.cpu(),\n",
         "            targets=targets.cpu().long(),\n", 2),
    ])

    # 3. train.py: new options, data paths, encoder initialisation, prior updates
    edit(zdir / "train.py", [
        ('        help="If True, use consistency-regularized CTC.",\n    )\n',
         '        help="If True, use consistency-regularized CTC.",\n    )\n\n'
         '    parser.add_argument(\n'
         '        "--output-downsampling-factor",\n        type=int,\n        default=2,\n'
         '        help="2 = 40 ms output frames (icefall default), 1 = 20 ms output frames.",\n    )\n\n'
         '    parser.add_argument(\n'
         '        "--ctc-prior-scale",\n        type=float,\n        default=0.0,\n'
         '        help="Scale of the CTC label priors. 0 = standard CTC.",\n    )\n', 1),
        ('def get_parser():\n    parser = argparse.ArgumentParser(\n'
         '        formatter_class=argparse.ArgumentDefaultsHelpFormatter\n    )\n',
         'def get_parser():\n    parser = argparse.ArgumentParser(\n'
         '        formatter_class=argparse.ArgumentDefaultsHelpFormatter\n    )\n\n'
         '    parser.add_argument("--train-cuts", type=str, default=None,\n'
         '                        help="Path to a training CutSet (jsonl.gz). Overrides LibriSpeech.")\n'
         '    parser.add_argument("--valid-cuts", type=str, default=None,\n'
         '                        help="Path to a validation CutSet (jsonl.gz). Overrides LibriSpeech.")\n'
         '    parser.add_argument("--init-ckpt", type=str, default=None,\n'
         '                        help="Checkpoint whose weights initialise this model at epoch 1.")\n'
         '    parser.add_argument("--init-modules", type=str, default="encoder_embed,encoder",\n'
         '                        help="Comma separated module names copied from --init-ckpt.")\n', 1),
        ("        output_downsampling_factor=2,\n",
         "        output_downsampling_factor=params.output_downsampling_factor,\n", 1),
        ("        use_attention_decoder=params.use_attention_decoder,\n",
         "        use_attention_decoder=params.use_attention_decoder,\n"
         "        ctc_prior_scale=params.ctc_prior_scale,\n", 1),
        ("    params.vocab_size = sp.get_piece_size()\n",
         "    params.vocab_size = sp.get_piece_size()\n"
         "    params.subsampling_factor = 2 * params.output_downsampling_factor\n", 1),
        ("        params=params, model=model, model_avg=model_avg\n    )\n",
         "        params=params, model=model, model_avg=model_avg\n    )\n\n"
         "    if params.init_ckpt and params.start_epoch == 1 and params.start_batch == 0:\n"
         "        init_state = torch.load(\n"
         "            params.init_ckpt, map_location=\"cpu\", weights_only=False\n"
         "        )[\"model\"]\n"
         "        prefixes = tuple(m + \".\" for m in params.init_modules.split(\",\"))\n"
         "        init_state = {k: v for k, v in init_state.items() if k.startswith(prefixes)}\n"
         "        assert len(init_state) > 0, params.init_modules\n"
         "        missing, unexpected = model.load_state_dict(init_state, strict=False)\n"
         "        assert len(unexpected) == 0, unexpected\n"
         "        logging.info(\n"
         "            f\"Initialised {len(init_state)} tensors from {params.init_ckpt}\"\n"
         "        )\n"
         "        if model_avg is not None:\n"
         "            model_avg.load_state_dict(model.state_dict())\n", 1),
        ("    if params.full_libri:\n",
         "    if params.train_cuts:\n"
         "        train_cuts = librispeech.load_manifest(params.train_cuts)\n"
         "    elif params.full_libri:\n", 1),
        ("        T = ((c.num_frames - 7) // 2 + 1) // 2\n",
         "        ds = params.output_downsampling_factor\n"
         "        T = ((c.num_frames - 7) // 2 + ds - 1) // ds\n", 1),
        ("    valid_cuts = librispeech.dev_clean_cuts()\n"
         "    valid_cuts += librispeech.dev_other_cuts()\n",
         "    if params.valid_cuts:\n"
         "        valid_cuts = librispeech.load_manifest(params.valid_cuts)\n"
         "    else:\n"
         "        valid_cuts = librispeech.dev_clean_cuts()\n"
         "        valid_cuts += librispeech.dev_other_cuts()\n", 1),
        ("        if params.print_diagnostics:\n            diagnostic.print_diagnostics()\n            break\n",
         "        if params.use_ctc:\n"
         "            (model.module if isinstance(model, DDP) else model).ctc_priors.update()\n\n"
         "        if params.print_diagnostics:\n            diagnostic.print_diagnostics()\n            break\n", 1),
    ])

    # 4. export-onnx-ctc.py: write the priors next to the ONNX file
    edit(zdir / "export-onnx-ctc.py", [
        ("    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)\n\n    model = OnnxModel(\n",
         "    import json\n\n"
         "    (Path(params.exp_dir) / \"ctc_priors.json\").write_text(\n"
         "        json.dumps(\n"
         "            {\n"
         "                \"scale\": float(model.ctc_priors.saved_scale),\n"
         "                \"log_priors\": model.ctc_priors.log_priors.tolist(),\n"
         "            }\n"
         "        )\n"
         "    )\n\n"
         "    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)\n\n    model = OnnxModel(\n", 1),
        # The relative position tables (CompactRelPositionalEncoding, max_len 2000) are fixed
        # when convert_scaled_to_non_scaled(is_onnx=True) scripts them (scripted forward skips
        # extend_pe), which limited the exported model to ~40 s of audio. One eager pass on
        # 121 s before the conversion extends every table to cover zipfa's 120 s limit.
        ("    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)\n",
         "    with torch.no_grad():\n"
         "        model.forward_encoder(\n"
         "            torch.zeros(1, 12100, 80), torch.tensor([12100], dtype=torch.int64)\n"
         "        )\n\n"
         "    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)\n", 1),
    ])
    print("all patches applied")


if __name__ == "__main__":
    main()
