import argparse
import os
import subprocess
import sys
from pathlib import Path

MMDET_CONFIG_TEMPLATE = """
_base_ = ["{base_cfg}"]

work_dir = "{work_dir}"
classes = {classes_tuple}
data_root = "{data_root}"
max_epochs = {epochs}
num_last_epochs = {num_last_epochs}
export_onnx_model = True
img_scale = (416, 416)
base_lr = {lr}

optim_wrapper = dict(
    optimizer=dict(lr=base_lr),
)

model = dict(
    bbox_head=dict(
        num_classes={num_classes},
        loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=True, reduction="sum", loss_weight={loss_cls_weight}),
    ),
    data_preprocessor=dict(
        batch_augments=[
            dict(
                type="BatchSyncRandomResize",
                random_size_range=(352, 480),
                size_divisor=32,
                interval=10,
            )
        ],
    ),
)

train_pipeline = [
    dict(type="Mosaic", img_scale=img_scale, pad_val=114.0),
    dict(
        type="RandomAffine",
        scaling_ratio_range=(0.5, 1.5),
        border=(-208, -208),
    ),
    dict(
        type="MixUp",
        img_scale=img_scale,
        ratio_range=(0.8, 1.4),
        pad_val=114.0,
    ),
    dict(type="YOLOXHSVRandomAug", hue_delta=10, saturation_delta=45, value_delta=45),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Resize", scale=img_scale, keep_ratio=True),
    dict(
        type="Pad",
        pad_to_square=True,
        pad_val=dict(img=(114.0, 114.0, 114.0)),
    ),
    dict(type="FilterAnnotations", min_gt_bbox_wh=(1, 1), keep_empty=True),
    dict(type="PackDetInputs"),
]

train_pipeline_stage2 = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="YOLOXHSVRandomAug", hue_delta=10, saturation_delta=45, value_delta=45),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Resize", scale=img_scale, keep_ratio=True),
    dict(
        type="Pad",
        pad_to_square=True,
        pad_val=dict(img=(114.0, 114.0, 114.0)),
    ),
    dict(type="FilterAnnotations", min_gt_bbox_wh=(1, 1), keep_empty=True),
    dict(type="PackDetInputs"),
]

base_train_ds = dict(
    type="CocoDataset",
    data_root=data_root,
    ann_file="{train_ann}",
    data_prefix=dict(img="{img_prefix}"),
    metainfo=dict(classes=classes),
    pipeline=[
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
    ],
    filter_cfg=dict(filter_empty_gt=False, min_size=1),
)

balanced_train_ds = dict(
    type="ClassBalancedDataset",
    oversample_thr=0.02,
    dataset=base_train_ds,
)

train_dataset = dict(
    type="MultiImageMixDataset",
    dataset=balanced_train_ds,
    pipeline=train_pipeline,
)

train_dataloader = dict(
    batch_size={batch_size},
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    dataset=train_dataset,
)

val_dataloader = dict(
    batch_size=16,
    num_workers=4,
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file="{val_ann}",
        data_prefix=dict(img="{img_prefix}"),
        metainfo=dict(classes=classes),
        test_mode=True,
    ),
)

test_dataloader = val_dataloader
val_evaluator = dict(type="CocoMetric", ann_file="{val_ann}", metric="bbox")
test_evaluator = val_evaluator
train_cfg = dict(max_epochs=max_epochs, type="EpochBasedTrainLoop", val_interval=5)
param_scheduler = [
    dict(type="mmdet.QuadraticWarmupLR", by_epoch=True, begin=0, end=min(3, max(1, max_epochs // 10)), convert_to_iter_based=True),
    dict(
        type="CosineAnnealingLR",
        eta_min=base_lr * 0.05,
        begin=min(3, max(1, max_epochs // 10)),
        T_max=max(1, max_epochs - num_last_epochs),
        end=max(1, max_epochs - num_last_epochs),
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(type="ConstantLR", by_epoch=True, factor=1, begin=max(1, max_epochs - num_last_epochs), end=max_epochs),
]
custom_hooks = [
    dict(type="YOLOXModeSwitchHook", num_last_epochs=num_last_epochs, priority=48),
    dict(type="SyncNormHook", priority=48),
    dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
]
load_from = "{pretrained_ckpt}"
"""


def load_classes(classes_path):
    return tuple(
        line.strip()
        for line in Path(classes_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edgeai-mmdet", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-ann", required=True)
    parser.add_argument("--val-ann", required=True)
    parser.add_argument("--img-prefix", default="JPEGImages/")
    parser.add_argument("--classes", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--arch", choices=["yolox_s_lite", "yolox_tiny_lite"], default="yolox_s_lite")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--num-last-epochs", type=int, default=10)
    parser.add_argument("--loss-cls-weight", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    classes = load_classes(args.classes)

    base_cfg = Path(args.edgeai_mmdet).resolve() / "configs_edgeailite" / "yolox" / f"{args.arch}.py"
    cfg_text = MMDET_CONFIG_TEMPLATE.format(
        base_cfg=str(base_cfg),
        work_dir=str(work_dir),
        classes_tuple=repr(classes),
        data_root=str(Path(args.data_root).resolve()),
        epochs=args.epochs,
        num_last_epochs=min(args.num_last_epochs, max(1, args.epochs // 2)),
        loss_cls_weight=args.loss_cls_weight,
        lr=args.lr,
        num_classes=len(classes),
        train_ann=str(Path(args.train_ann).resolve()),
        val_ann=str(Path(args.val_ann).resolve()),
        img_prefix=args.img_prefix,
        batch_size=args.batch_size,
        pretrained_ckpt=str(Path(args.pretrained).resolve()),
    )

    cfg_file = work_dir / f"fod_{args.arch}.py"
    cfg_file.write_text(cfg_text.strip() + "\n", encoding="utf-8")

    train_script = Path(args.edgeai_mmdet).resolve() / "tools" / "train.py"
    os.chdir(Path(args.edgeai_mmdet).resolve())
    if args.gpus > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={args.gpus}",
            str(train_script),
            str(cfg_file),
            "--launcher=pytorch",
        ]
    else:
        cmd = [sys.executable, str(train_script), str(cfg_file)]

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
