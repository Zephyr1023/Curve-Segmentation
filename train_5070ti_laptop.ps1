$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$DataRoot = Get-ChildItem -LiteralPath $RepoRoot -Directory |
  Where-Object { $_.Name -like "*_split" } |
  Select-Object -First 1 -ExpandProperty FullName

if (-not $DataRoot) {
  throw "Could not find a *_split dataset directory under $RepoRoot"
}

python train.py `
  --model sota `
  --preset chart `
  --train_dir (Join-Path $DataRoot "train") `
  --val_dir (Join-Path $DataRoot "val") `
  --output_dir "checkpoints_5070ti_curve_synth240" `
  --img_size 512 `
  --batch_size 2 `
  --accum_steps 4 `
  --epochs 180 `
  --lr 2e-4 `
  --weight_decay 1e-4 `
  --warmup_epochs 5 `
  --loss_ramp_epochs 10 `
  --grad_clip 1.0 `
  --grad_checkpoint `
  --num_workers 0 `
  --num_queries 96 `
  --polyline_points 128 `
  --legend_queries `
  --ema_decay 0.999 `
  --save_every 10 `
  --log_every 20
