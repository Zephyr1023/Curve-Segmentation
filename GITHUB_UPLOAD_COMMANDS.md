# GitHub Upload Commands

Target repository:

```text
https://github.com/fzzf1023/Mamba_3-Curve-Segmentation
```

This package is a code/documentation package. It intentionally excludes datasets,
model checkpoints, virtual environments, caches, generated visualizations, and
large training outputs.

## Option A: GitHub CLI, recommended

Run once if you have not logged in:

```powershell
gh auth login
```

Then upload this package to the repository:

```powershell
$repo = "https://github.com/fzzf1023/Mamba_3-Curve-Segmentation.git"
$src = "D:\图表数字化\曲线提取\mamba3改进版\github_upload_package"
$work = "D:\图表数字化\曲线提取\mamba3改进版\github_push_work"

if (Test-Path $work) { Remove-Item -LiteralPath $work -Recurse -Force }
git clone $repo $work
Copy-Item -Path "$src\*" -Destination $work -Recurse -Force
Set-Location $work
git add .
git commit -m "Update Mamba3 curve extraction project files"
git push origin main
```

If the repository default branch is `master`, replace the last line with:

```powershell
git push origin master
```

## Option B: Pure git with HTTPS token

Use this if you do not use GitHub CLI. GitHub no longer accepts account
passwords for git push, so use a Personal Access Token when prompted.

```powershell
$repo = "https://github.com/fzzf1023/Mamba_3-Curve-Segmentation.git"
$src = "D:\图表数字化\曲线提取\mamba3改进版\github_upload_package"
$work = "D:\图表数字化\曲线提取\mamba3改进版\github_push_work"

if (Test-Path $work) { Remove-Item -LiteralPath $work -Recurse -Force }
git clone $repo $work
Copy-Item -Path "$src\*" -Destination $work -Recurse -Force
Set-Location $work
git add .
git commit -m "Update Mamba3 curve extraction project files"
git push
```

## Check before pushing

```powershell
Set-Location "D:\图表数字化\曲线提取\mamba3改进版\github_push_work"
git status
git log --oneline -3
```

## Large files

Do not upload the following to normal GitHub unless you intentionally use Git LFS:

```text
全部数据_split/
*.pth
*.pt
checkpoints*/
training_logs/
accuracy_vis*/
```

