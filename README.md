# Irodori-TTS-500M-v2-VoiceDesign with Google Colab

[Irodori-TTS-500M-v2-VoiceDesign](https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign) を Google Colab 上で手軽に動かすためのノートブックと WebUI です。  
単発生成に加えて、piper-plus 学習向けのバッチ音声データセット生成にも対応しています。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shinshin86/Irodori-TTS-500M-v2-VoiceDesign-with-colab/blob/main/Irodori_TTS_VoiceDesign.ipynb)

## Colabでの使い方

1. 上の **Open in Colab** バッジをクリック
2. ランタイムのタイプを **GPU** に変更
3. ノートブックを上から順に実行
4. 表示された `https://...trycloudflare.com` の URL を開く
5. `Preview Voice` で声を確認する
6. 気に入ったら `Use This Voice For Batch` で承認する
7. `Batch Dataset` で CSV をアップロードして一括生成する

Colab の主導線は `WebUIで声確認 -> 承認 -> バッチ生成 -> zip取得` です。ノートブック側のコード編集は基本不要です。

## WebUIの機能

### Preview Voice

- **Preview Text**: 試聴したい日本語テキスト
- **Caption / Style Prompt**: 声質・感情・話し方の指定
- **Seed**: 任意。声の再現性を高めたいときに指定
- **Use This Voice For Batch**: 気に入った caption / seed をバッチ生成用に承認

### Batch Dataset

- CSV をアップロードして `wav/{id}.wav`, `metadata.csv`, `generation_log.jsonl` を生成
- **Create ZIP export** を有効にすると、生成後に zip をそのままダウンロード可能
- 標準では承認済みの caption / seed を全行へ固定適用
- `Use caption/seed from CSV when present (advanced)` を有効にすると、CSV の `caption` / `seed` を優先しつつ空欄は承認済み設定で補完

## 入力CSV仕様

- 必須列: `id`, `text`
- 任意列: `caption`, `seed`

CSV 例:

```csv
id,text,caption,seed
utt001,こんにちは。今日はよろしくお願いします。,,
utt002,それでは今日の配信を始めます。,やわらかく落ち着いた声で自然に読み上げてください。,42
utt003,最後まで聞いてくれてありがとう。,,
```

### 注意点

- `text` に `|` や改行が含まれる行は `metadata.csv` を壊すため、その行だけ失敗として `generation_log.jsonl` に記録されます
- `id` 重複時は先勝ちです。後続の重複行は失敗ログに記録されます
- 行単位の失敗ではバッチ全体は止まりません

## 出力構造

```text
dataset_yuna/
  wav/
    {id}.wav
  metadata.csv
  generation_log.jsonl
dataset_yuna.zip
```

- `metadata.csv`: `id|text` 形式
- `generation_log.jsonl`: 行ごとの成功・失敗ログ

## CLIでのバッチ生成

WebUI が主導線ですが、`batch_generate.py` を直接使うこともできます。

```bash
python batch_generate.py \
  --input_csv sample_batch.csv \
  --output_dir dataset_yuna \
  --zip
```

### 固定voiceモード

承認済み voice に近い運用を CLI で再現したい場合は `--voice_mode fixed` を使います。

```bash
python batch_generate.py \
  --input_csv sample_batch.csv \
  --output_dir dataset_yuna \
  --default_caption "calm young Japanese female voice, soft and natural delivery" \
  --default_seed 42 \
  --voice_mode fixed \
  --zip
```

## 注意

- このリポジトリは **Irodori-TTS で教師データを作る用途** を想定しています
- Irodori-TTS モデルを piper-plus へ **直接変換** するものではありません
- 声の一貫性を優先するなら、caption は固定寄りにして seed も安定させるのがおすすめです

## 必要環境

- Google Colab
- GPU ランタイム: T4 以上推奨

## 構成

- `Irodori_TTS_VoiceDesign.ipynb` - Colab ノートブック
- `simple_app.py` - Preview + Batch Dataset の Gradio WebUI
- `batch_generate.py` - CSV 入力のバッチ生成 CLI
- `generation_backend.py` - 単発/バッチ共通の生成バックエンド

## クレジット

- モデル: [Aratako/Irodori-TTS-500M-v2-VoiceDesign](https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign)
- 推論コード: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)

## ライセンス

MIT
