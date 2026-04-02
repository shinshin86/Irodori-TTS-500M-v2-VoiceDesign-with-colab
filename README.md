# Irodori-TTS-500M-v2-VoiceDesign with Google Colab

[Irodori-TTS-500M-v2-VoiceDesign](https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign) を Google Colab 上で手軽に動かすためのノートブックとシンプルなWebUIです。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shinshin86/Irodori-TTS-500M-v2-VoiceDesign-with-colab/blob/main/Irodori_TTS_VoiceDesign.ipynb)

## 使い方

1. 上の **Open in Colab** バッジをクリック
2. ランタイムのタイプを **GPU** に変更（メニュー → ランタイム → ランタイムのタイプを変更）
3. セルを上から順に実行
4. 最後のセルで表示される `https://xxx.trycloudflare.com` のURLをクリックしてWebUIにアクセス

## WebUIの機能

- **Text**: 読み上げたい日本語テキストを入力
- **Caption / Style Prompt**: 声質・感情・話し方をテキストで指定（任意）
- 生成された音声はブラウザ上で再生・ダウンロード可能

### キャプションの例

```
落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。
```

```
明るく元気な男性の声で、はきはきと読み上げてください。
```

## 必要環境

- Google Colab（GPU ランタイム: T4以上推奨）
- T4 GPUで動作確認済み

## 構成

- `Irodori_TTS_VoiceDesign.ipynb` - Colabノートブック
- `simple_app.py` - シンプルなGradio WebUI

## クレジット

- モデル: [Aratako/Irodori-TTS-500M-v2-VoiceDesign](https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign)
- 推論コード: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)

## ライセンス

MIT
