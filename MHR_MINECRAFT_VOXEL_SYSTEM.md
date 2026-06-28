# MHR Minecraft Voxel Rendering System

## 1. 概要

このドキュメントは、`fast_sam_3dbody_frontend-3D.py` を使って人物動画から
MHR 3Dボディを推定し、通常の三角形メッシュまたはMinecraft風Voxelモデルとして
描画するシステムの構成と使い方をまとめたものです。

本システムでは主に次の出力ができます。

- MHR三角形メッシュのオーバーレイ
- Minecraft風Voxelモデルの4画面プレビュー
- Minecraft風Voxelモデルのみの透明背景動画
- 手・足先Voxelを追加したモデル
- 検出人物領域を白くした合成動画
- Unity確認用のMHR70関節・カメラ・部位情報JSONL

対象スクリプト:

```text
SAM3DBody-cpp/fast_sam_3dbody_frontend-3D.py
```

## 2. システム構成

```mermaid
flowchart LR
    A["入力画像・動画・Webカメラ"] --> B["C++推論エンジン"]
    B --> C["YOLO人物検出"]
    C --> D["DINO Backbone + Decoder"]
    D --> E["GGUF MHR/Camera Head"]
    E --> F["姿勢・体型・カメラパラメータ"]
    F --> G["Python MHR Body Model"]
    G --> H["18439頂点・MHR70関節"]
    H --> I{"描画モード"}
    I --> J["MHR三角形メッシュ"]
    I --> K["Minecraft Voxel"]
    K --> L["手動頂点ラベルで各Boxを構築"]
    L --> M["64x32 Skin UVを各面へ割り当て"]
    J --> N["画像・動画出力"]
    M --> N
```

### 2.1 C++推論エンジン

`build/libfast_sam_3dbody.so` をPythonから`ctypes`で呼び出します。

主な処理:

1. YOLOで人物を検出する
2. BackboneとDecoderで人物特徴を抽出する
3. GGUFのMHR/Camera Headで姿勢、体型、カメラパラメータを推定する

### 2.2 Python MHR Body Model

C++側が出力したパラメータをSAM-3D-BodyのPython MHRモデルへ渡し、次を復元します。

- `pred_vertices`: 18439個の3D頂点
- `j3d`: MHR70の3D関節
- `pred_cam_t`: カメラ空間上のモデル位置
- `pred_keypoints_2d`: 画像上の投影座標

## 3. MHRメッシュ描画

通常のメッシュ描画では、次の2つを使って三角形モデルを作ります。

- `pred_vertices`: 三角形を構成する頂点座標
- `model.head_pose.faces`: どの3頂点を1つの三角形として結ぶかを示す固定トポロジー

概念的には次の関係です。

```text
triangle = vertices[faces[i]]
```

`faces[i]` が3つの頂点インデックスを持ち、その頂点を結んで1枚の三角形を作ります。

色情報は`vertices`や`faces`には含まれていません。現在のMHRメッシュ描画では
レンダラー側のマテリアル色とライトによって色を付けています。

このPythonフロントエンドのMHRメッシュ描画では、`body_mesh.tri`や`body.bvh`を
三角形トポロジーとして使用していません。

- `body_mesh.tri`: 別のGLレンダラーで利用されるメッシュデータ
- `body.bvh`: 骨格モーションを表すデータであり、面の結び方や色情報ではない

## 4. Minecraft Voxel描画

Minecraftモードは、MHRの三角形メッシュをVoxelへ変換しているわけではありません。
MHR頂点とMHR70関節から、頭、胴体、腕、脚の向き・中心・サイズを推定し、
部位ごとに独立した直方体メッシュを生成します。

標準部位:

- 頭
- 胴体
- 左右の上腕
- 左右の肘から手首
- 左右の骨盤から膝
- 左右のすね

オプション部位:

- 左右の手
- 左右の足先

手と足先は実装されていますが、デフォルトでは非表示です。

### 4.1 手動頂点ラベル

Voxelの各面方向を安定して決めるため、次のファイルを使用します。

```text
mhr_manual_vertex_labels.json
```

このJSONには、MHR頂点に対する次のようなラベルが入っています。

- `head_front_surface`
- `head_back_surface`
- `head_left_surface`
- `head_right_surface`
- `head_top_surface`
- `torso_front_surface`
- `left_upper_arm_front_surface`
- `right_lower_leg_tip_section`

各ラベルに属する頂点群の中心や広がりから、各Voxelの以下を計算します。

- 中心位置
- 幅、高さ、奥行き
- front/back/left/right/up方向
- 関節に沿ったローカル座標系

これにより、腕や脚が回転してもスキンの正面・背面・左右面が人体方向に追従します。

手は手首と指先関節、足先は足首、つま先、かかと関節から追加Boxを作ります。

## 5. Minecraft SkinとUV

テクスチャモードでは、`--skin-dir`にある左右2枚の64x32 PNGを読み込みます。

既定ディレクトリ:

```text
mincraft_skins/64x32/
```

ファイル名には次の末尾が必要です。

```text
*_Right.png
*_Left.png
```

左右のSkinを1つの内部アトラスへ結合し、8倍のNearest Neighbor拡大を行います。
この拡大は色を補間せず、Minecraft SkinのPixel境界を保ったままレンダリングするためのものです。

### 5.1 頭と胴体

頭と胴体は64x32 Skinの標準的なfront/back/left/right/top/bottom領域を使います。
元画像の1 Pixelを複数のレンダリングPixelへNearest Neighborで展開するため、
線形補間によるぼけを抑えています。

### 5.2 腕のAlex/Steve切り替え

デフォルトはAlex Slimモデルです。

```bash
--minecraft-arm-model alex
```

Alexでは腕の側面幅を3 Pixelとして扱います。

```text
top:    (44, 16) - (47, 20)
bottom: (47, 16) - (50, 20)
right:  (40, 20) - (43, 32)
front:  (43, 20) - (47, 32)
left:   (47, 20) - (50, 32)
back:   (50, 20) - (54, 32)
```

Steve型を使う場合:

```bash
--minecraft-arm-model steve
```

### 5.3 腕と脚の縦分割

1本の腕・脚用Skinを、関節ごとのBoxへ次の範囲で分割します。

| 部位 | SkinのY範囲 |
|---|---:|
| 上腕 | 20-25 |
| 肘から手首 | 25-29 |
| 手 | 29-32 |
| 骨盤から膝 | 20-24 |
| すね | 24-29 |
| 足先 | 29-32 |

腕と脚の断面には専用画像がないため、Skin本体から取得した代表色の単色面を使用します。

## 6. 出力モード

### 6.1 4画面プレビュー

```bash
--minecraft-output-mode preview
```

現在のMinecraftプレビューは横方向に次を連結します。

```text
元画像 | 正面オーバーレイ | 白背景の側面モデル | 正面オーバーレイ
```

出力幅は入力幅の4倍です。

### 6.2 正面モデルのみ + 透明背景

```bash
--minecraft-output-mode model-front-alpha
```

入力画像を表示せず、正面VoxelモデルだけをBGRAで描画します。
背景alphaは0、モデル部分alphaは255です。出力解像度は入力と同じです。

拡張子によってエンコード方式が変わります。

| 拡張子 | Codec | Alpha |
|---|---|---|
| `.mov` | ProRes 4444 | 対応 |
| `.webm` | VP9 `yuva420p` | 対応 |
| `.mp4` | この透明出力には非推奨 | 一般的なH.264では非対応 |

動画プレイヤーによっては、透明部分が黒背景として表示されます。
また、Windows標準プレイヤーでVP9 WebMを再生するには、環境によってVP9コーデックが必要です。
透明性の最終確認は、alpha対応の編集・合成ソフトまたはブラウザで行ってください。

## 7. セットアップ

想定ディレクトリ:

```text
/home/uchig/projects/
├── SAM3DBody-cpp/
└── Fast-SAM-3D-Body/
```

必要な主な要素:

- `SAM3DBody-cpp/build/libfast_sam_3dbody.so`
- `SAM3DBody-cpp/onnx/`
- `Fast-SAM-3D-Body/checkpoints/sam-3d-body-dinov3/model.ckpt`
- `Fast-SAM-3D-Body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt`
- Python環境 `SAM3DBody-cpp/venv_3d/`
- `ffmpeg`
- EGL/OpenGLが利用可能な実行環境

作業ディレクトリへ移動:

```bash
cd /home/uchig/projects/SAM3DBody-cpp
```

引数一覧:

```bash
./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py --help
```

ヘッドレス環境では、通常は次の環境変数を付けます。

```bash
PYOPENGL_PLATFORM=egl
```

## 8. 基本的な使い方

### 8.1 MHRメッシュの表示

```bash
PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py \
  --from input_movies/test4.mp4 \
  --render-mode mesh \
  --headless \
  --out out_mesh.mp4
```

### 8.2 Minecraft Voxelのプレビュー

```bash
PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py \
  --from input_movies/test4.mp4 \
  --render-mode minecraft \
  --minecraft-output-mode preview \
  --minecraft-skin-mode texture \
  --minecraft-arm-model alex \
  --headless \
  --out out_minecraft_preview.mp4
```

### 8.3 手足先を含む透明WebM

```bash
PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py \
  --from input_movies/test4.mp4 \
  --render-mode minecraft \
  --minecraft-output-mode model-front-alpha \
  --minecraft-skin-mode texture \
  --minecraft-arm-model alex \
  --voxel-head-scale 1.35 \
  --voxel-hands \
  --voxel-feet \
  --headless \
  --out out_minecraft_model_front_alpha_hands_feet.webm
```

ワンライナー:

```bash
cd /home/uchig/projects/SAM3DBody-cpp && PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py --from input_movies/test4.mp4 --render-mode minecraft --minecraft-output-mode model-front-alpha --minecraft-skin-mode texture --minecraft-arm-model alex --voxel-head-scale 1.35 --voxel-hands --voxel-feet --headless --out out_minecraft_model_front_alpha_hands_feet.webm
```

### 8.4 手足先なしの透明WebM

`--voxel-hands`と`--voxel-feet`を指定しなければ、手と足先は表示されません。

```bash
PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py \
  --from input_movies/test4.mp4 \
  --render-mode minecraft \
  --minecraft-output-mode model-front-alpha \
  --minecraft-skin-mode texture \
  --headless \
  --out out_model_only.webm
```

### 8.5 頭の大きさと位置の調整

頭を大きくする:

```bash
--voxel-head-scale 1.50
```

頭をローカル上方向へ移動する:

```bash
--voxel-head-offset-y 0.10
```

`--voxel-head-offset-y`は頭Cubeの大きさを1.0とした単位です。
負の値を指定するとローカル下方向へ移動します。

### 8.6 人物領域を白くして合成

```bash
--person-white-mask
```

透明度とBBox拡大量も指定できます。

```bash
--person-white-mask \
--person-white-mask-alpha 1.0 \
--person-white-mask-expand 0.05
```

このMaskは人物のPixel単位セグメンテーションではなく、検出BBoxを白くする機能です。

### 8.7 単色Voxel

64x32テクスチャを使わず、Skinから取得した代表色で描画します。

```bash
--minecraft-skin-mode solid
```

### 8.8 Webカメラ

```bash
PYOPENGL_PLATFORM=egl ./venv_3d/bin/python fast_sam_3dbody_frontend-3D.py \
  --from 0 \
  --render-mode minecraft
```

GUI表示中は`q`または`Esc`で終了します。

## 9. Unity用JSONL

次の引数でフレームごとの姿勢情報をJSON Lines形式で保存できます。

```bash
--pose-jsonl-out output_pose.jsonl
```

主な保存内容:

- フレーム番号
- 入力画像サイズ
- 主点座標
- 人物BBox
- 焦点距離
- カメラ位置
- MHR70関節名と3D座標
- 2D投影座標
- 手動頂点ラベルまたは固定部位テーブルから作った部位頂点
- デバッグ用関節角度

手動ラベルは`--mhr-manual-vertex-labels`で変更できます。

```bash
--mhr-manual-vertex-labels mhr_manual_vertex_labels.json
```

## 10. 主要オプション

| オプション | 既定値 | 説明 |
|---|---:|---|
| `--from` | `0` | Webカメラ番号、画像、動画 |
| `--render-mode` | `mesh` | `mesh`または`minecraft` |
| `--minecraft-output-mode` | `preview` | 4画面または透明モデルのみ |
| `--minecraft-skin-mode` | `texture` | `texture`または`solid` |
| `--minecraft-arm-model` | `alex` | `alex`または`steve` |
| `--voxel-hands` | 無効 | 手Boxを追加 |
| `--voxel-feet` | 無効 | 足先Boxを追加 |
| `--voxel-head-scale` | `1.35` | 頭Cubeの倍率 |
| `--voxel-head-offset-y` | `0.0` | 頭Cubeのローカル上下Offset |
| `--person-white-mask` | 無効 | 人物BBoxを白くする |
| `--headless` | 無効 | GUIを表示しない |
| `--out` | 空 | 出力ファイル |
| `--cuda` | `0` | C++エンジンのCUDA Device。CPUは`-1` |
| `--device` | 自動 | Python MHRモデルの`cuda`または`cpu` |
| `--max-skeletons` | `0` | 最大人物数。0は無制限 |
| `--pose-jsonl-out` | 空 | Unity用JSONL出力 |

## 11. 調整とトラブルシューティング

### Skinの面方向が合わない

`mhr_manual_vertex_labels.json`のfront/back/left/rightラベルを確認してください。
Voxelの面方向は、このラベルに属する頂点群から決まります。

### 頭が横長に見える

頭の3D寸法はCubeですが、頭の向きと透視投影により正面と側面が同時に見えると、
画面上のシルエットが横長に見えることがあります。まず次を調整してください。

```bash
--voxel-head-scale 1.35
--voxel-head-offset-y 0.0
```

### Skinがぼける

システム内では64x32 SkinをNearest Neighborで8倍へ拡大しています。
元Skin自体に補間済みのぼけがある場合は、64x32の原寸Pixel Artを使用してください。

### 青が黄色など別の色に見える

OpenCVはBGR、PIL/pyrenderはRGBを使用します。このスクリプト内では変換を行っています。
独自処理を追加する場合は、BGR/RGB順序を確認してください。

### WebMが再生できない

VP9対応プレイヤーを使用してください。Windows環境によってはVP9 Video Extensionsが必要です。
再生確認だけならChrome、Edge、VLCなども利用できます。

### WebMの透明背景が黒く見える

プレイヤーがalpha合成表示に対応していない場合、透明部分は黒く表示されます。
ファイルには`alpha_mode=1`が付いていても、プレイヤー側で透明表示されるとは限りません。

確認例:

```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate:stream_tags=alpha_mode \
  -of default=noprint_wrappers=1 \
  out_minecraft_model_front_alpha_hands_feet.webm
```

### EGL/OpenGLエラー

ヘッドレス実行時は次を付けてください。

```bash
PYOPENGL_PLATFORM=egl
```

GPU、EGL、Mesa、NVIDIA WSL環境が正しく利用できることも確認してください。

## 12. 関連ファイル

| ファイル | 役割 |
|---|---|
| `fast_sam_3dbody_frontend-3D.py` | 推論、MHR復元、描画、動画出力 |
| `mhr_manual_vertex_labels.json` | Voxel各面方向の手動頂点ラベル |
| `mhr_vertex_parts.json` | 固定MHR頂点部位テーブル |
| `mincraft_skins/64x32/*_Right.png` | 右側用64x32 Skin |
| `mincraft_skins/64x32/*_Left.png` | 左側用64x32 Skin |
| `build/libfast_sam_3dbody.so` | C++推論エンジン |
| `onnx/` | YOLO、Backbone、Decoder、GGUFなど |
| `unity_scripts/MhrPoseJsonlPreview.cs` | Unity側JSONL確認用スクリプト |

