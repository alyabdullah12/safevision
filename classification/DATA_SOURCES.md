# Dataset population guide (legal / public sources only)

This project ships the **folder structure** and training pipeline.
You must populate `dataset/train|val|test/<class>/` yourself with **legal, publicly usable** images.

## Everyday objects
- Open Images V7 (https://storage.googleapis.com/openimages/web/index.html)
- COCO images (everyday objects only)
- Roboflow Universe public classification datasets
- Your own photos of shop/office items (no faces)

## Weapon / harmful classes
Use only **public research datasets** that permit redistribution for research, e.g.:
- Roboflow Universe public weapon/knife detection sets (export as classification crops)
- Academic datasets with explicit research licenses

**Do not**:
- Scrape private CCTV
- Generate instructional/how-to weapon content
- Use images that identify real people without consent

## Suggested workflow
1. Download a public dataset or take your own photos.
2. Crop tightly around the object.
3. Place crops into the matching class folder under train/val/test (70/15/15).
4. Run: `python classification/check_classification_dataset.py`
5. Train: `python classification/train_classifier.py`

## Minimum viable size for a prototype
~50–100 images per class is enough to validate the pipeline.
For production accuracy aim for 300+ varied images per class.
