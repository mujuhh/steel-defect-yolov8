# 对比模型（MMDetection）

这 4 个模型用 [MMDetection](https://github.com/open-mmlab/mmdetection) 3.x 训练，使用与 YOLO 系列相同的数据划分（COCO 格式），每个模型训练 24 个 epoch，每 4 个 epoch 在验证集上评估一次。

| 目录 | 配置文件 | 主干网络 |
|---|---|---|
| faster-rcnn/ | faster-rcnn_r50_fpn_2x_coco.py | ResNet-50 + FPN |
| mask-rcnn/ | mask-rcnn_r50_fpn_2x_coco.py | ResNet-50 + FPN |
| ssd/ | ssd512_coco.py | VGG-16 |
| tood/ | tood_r50_fpn_ms-2x_coco.py | ResNet-50 + FPN |

`train.log` 是完整训练日志。搜索 `bbox_mAP_copypaste` 可以看到每次评估的 6 个数：AP、AP<sub>50</sub>、AP<sub>75</sub>、AP<sub>S</sub>、AP<sub>M</sub>、AP<sub>L</sub>。主 README 中引用的是最后一轮（第 24 轮）的结果。

## 复现

配置文件里的数据路径沿用 COCO 的目录结构（`data/coco/annotations/instances_train2017.json`、`train2017/` 等），类别数已改为 6。复现时：

1. 用 `tools/prepare_data.py` 生成数据（`annotations/*.json` 即 COCO 格式标注）。
   这些配置文件里没有写类别名（`metainfo`），原实验应是直接改了 MMDetection 中 `CocoDataset` 的默认类别。复现时建议在配置的 train / val / test dataloader 的 `dataset` 中显式加上：
   `metainfo=dict(classes=('crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches'))`。MMDetection 按类别名匹配标注，所以 JSON 中的 `category_id` 从 0 还是从 1 开始都可以。
2. 把图片和标注放到配置指定的位置，或直接修改配置中的 `data_root` / `ann_file` / `data_prefix`。
3. 在 MMDetection 仓库中运行：

```bash
python tools/train.py /path/to/faster-rcnn_r50_fpn_2x_coco.py
```
