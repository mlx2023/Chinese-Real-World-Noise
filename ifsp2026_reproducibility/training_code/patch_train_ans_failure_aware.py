from pathlib import Path


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Pattern not found:\n{old}")
    return text.replace(old, new, 1)


def main() -> int:
    path = Path("train_ans.py")
    text = path.read_text(encoding="utf-8")

    if "build_failure_aware_sampler" not in text:
        text = replace_once(
            text,
            "from ans_training.dataset import DnsMagPhaDataset, collate_dns, resolve_pairs\n",
            "from ans_training.dataset import DnsMagPhaDataset, collate_dns, resolve_pairs\n"
            "from ans_training.sampler import build_failure_aware_sampler\n",
        )

    if "--failure-ratio" not in text:
        marker = '    parser.add_argument(\n        "--no-init-from-pretrained",\n'
        insert = (
            '    parser.add_argument("--stage", type=str, default="standard", choices=["standard", "failure_aware"])\n'
            '    parser.add_argument("--resume-ckpt", type=str, default="", help="Load model weights from a specific checkpoint before training")\n'
            '    parser.add_argument("--train-metadata", type=str, default="", help="CSV with utt_id and group columns for failure-aware sampling")\n'
            '    parser.add_argument("--failure-groups", type=str, default="", help="failure_groups.json produced from validation analysis")\n'
            '    parser.add_argument("--failure-ratio", type=float, default=0.5, help="Sampling mass assigned to failure-group samples")\n\n'
        )
        text = replace_once(text, marker, insert + marker)

    if "train_sampler = None" not in text:
        marker = "    train_loader = DataLoader(\n"
        insert = (
            '    train_sampler = None\n'
            '    if str(getattr(args, "stage", "standard")) == "failure_aware":\n'
            '        train_sampler, sampler_info = build_failure_aware_sampler(\n'
            '            train_ds,\n'
            '            train_metadata_csv=str(getattr(args, "train_metadata", "") or ""),\n'
            '            failure_groups_json=str(getattr(args, "failure_groups", "") or ""),\n'
            '            failure_ratio=float(getattr(args, "failure_ratio", 0.5) or 0.5),\n'
            '            seed=int(getattr(args, "seed", 0) or 0),\n'
            '        )\n'
            '        print(f"Failure-aware sampler enabled: {sampler_info}")\n\n'
        )
        text = replace_once(text, marker, insert + marker)

    text = replace_once(
        text,
        "        shuffle=True,\n        num_workers=args.num_workers,\n",
        "        shuffle=(train_sampler is None),\n        sampler=train_sampler,\n        num_workers=args.num_workers,\n",
    )

    if "resume_ckpt = str(getattr(args, \"resume_ckpt\"" not in text:
        marker = "    if args.resume and os.path.exists(ckpt_last):\n"
        insert = (
            '    resume_ckpt = str(getattr(args, "resume_ckpt", "") or "").strip()\n'
            '    if resume_ckpt:\n'
            '        if not os.path.isabs(resume_ckpt):\n'
            '            resume_ckpt = os.path.abspath(resume_ckpt)\n'
            '        ckpt_obj = torch.load(resume_ckpt, map_location=device)\n'
            '        state_dict = ckpt_obj.get("model", ckpt_obj) if isinstance(ckpt_obj, dict) else ckpt_obj\n'
            '        model.load_state_dict(state_dict, strict=True)\n'
            '        print(f"Loaded model weights for second-stage training: {resume_ckpt}")\n'
            '        args.resume = False\n\n'
        )
        text = replace_once(text, marker, insert + marker)

    path.write_text(text, encoding="utf-8")
    print("Patched train_ans.py for failure-aware fine-tuning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

