# Kept for compatibility: the 256-input case of run_board_eval3.ps1.
# Usage: pwsh run_board_eval2.ps1 -Suffix _int8_normal.rknn -Label name -CategoryList "a,b" [-SeedCsv path] [-DefaultTag random768_c0.01]
param([string]$Suffix, [string]$Label, [string]$CategoryList, [string]$SeedCsv = '', [string]$DefaultTag = 'random768_c0.01')
& pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix $Suffix -Label $Label -CategoryList $CategoryList -SeedCsv $SeedCsv -DefaultTag $DefaultTag -DirSuffix _256
