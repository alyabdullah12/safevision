import os
import sys
import argparse
import json
import torch
from PIL import Image
from torchvision import transforms

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from training.dataset import CLASS_NAMES
from training.model import get_model

class ExpressionPredictor:
    def __init__(self, model_path="models/best_model.pt", confidence_threshold=0.40):
        self.device = torch.device("cpu")
        self.confidence_threshold = confidence_threshold
        self.class_names = CLASS_NAMES
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at {model_path}")
            
        # Load model checkpoint
        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model = get_model(num_classes=len(self.class_names), in_channels=1).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def predict_image(self, image_path):
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}"}
            
        try:
            with Image.open(image_path) as img:
                img_gray = img.convert("L")
                tensor = self.transform(img_gray).unsqueeze(0).to(self.device)
                
            with torch.no_grad():
                logits = self.model(tensor)
                probabilities = torch.softmax(logits, dim=1).squeeze(0)
                conf, pred_idx = torch.max(probabilities, dim=0)
                
            conf_pct = float(conf.item() * 100.0)
            class_id = int(pred_idx.item())
            predicted_class = self.class_names[class_id]
            
            # Format class distribution
            distribution = {self.class_names[i]: round(float(probabilities[i].item() * 100.0), 2) for i in range(len(self.class_names))}
            
            if conf.item() < self.confidence_threshold:
                final_expr = "Unknown / Low Confidence"
                is_confident = False
            else:
                final_expr = predicted_class
                is_confident = True
                
            return {
                "image": str(image_path),
                "expression": final_expr,
                "raw_prediction": predicted_class,
                "confidence": round(conf_pct, 2),
                "is_confident": is_confident,
                "distribution": distribution
            }
        except Exception as e:
            return {"error": str(e), "image": str(image_path)}

    @staticmethod
    def evaluate_face_quality(crop_bgr, min_size=28, min_laplacian_var=15.0):
        """
        Check face resolution, blur (Laplacian variance), and extreme lighting before emotion classification.
        Returns dict with keys: is_acceptable, status ('VALID', 'FACE_TOO_SMALL', 'LOW_QUALITY', 'NO_VISIBLE_FACE'),
        width, height, blur_score, brightness, reason.
        """
        if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return {
                "is_acceptable": False,
                "status": "NO_VISIBLE_FACE",
                "reason": "Empty or missing face crop",
                "width": 0,
                "height": 0,
                "blur_score": 0.0,
                "brightness": 0.0,
            }
        import cv2
        import numpy as np

        h, w = crop_bgr.shape[:2]
        if w < min_size or h < min_size:
            return {
                "is_acceptable": False,
                "status": "FACE_TOO_SMALL",
                "reason": f"Face crop {w}x{h}px below minimum {min_size}x{min_size}px",
                "width": int(w),
                "height": int(h),
                "blur_score": 0.0,
                "brightness": 0.0,
            }

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr
        gray_48 = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA) if (w != 48 or h != 48) else gray
        blur_score = float(cv2.Laplacian(gray_48, cv2.CV_32F).var())
        brightness = float(np.mean(gray_48))

        if blur_score < min_laplacian_var or brightness < 14.0 or brightness > 245.0:
            return {
                "is_acceptable": False,
                "status": "LOW_QUALITY",
                "reason": f"Low sharpness (var={blur_score:.1f}) or extreme lighting (mean={brightness:.1f})",
                "width": int(w),
                "height": int(h),
                "blur_score": round(blur_score, 2),
                "brightness": round(brightness, 2),
                "_gray_48": gray_48,
            }

        return {
            "is_acceptable": True,
            "status": "VALID",
            "reason": "OK",
            "width": int(w),
            "height": int(h),
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
            "_gray_48": gray_48,
        }

    def _format_Output_from_probs(self, probabilities, quality_info=None, enforce_quality=True):
        """Format single sample probability vector into standardized emotion prediction dict with uncertainty gating."""
        import numpy as np

        probs_np = (
            probabilities.detach().cpu().numpy()
            if hasattr(probabilities, "detach")
            else np.asarray(probabilities, dtype=np.float32)
        )
        sorted_idx = np.argsort(probs_np)[::-1]
        class_id = int(sorted_idx[0])
        second_id = int(sorted_idx[1]) if len(sorted_idx) > 1 else class_id

        conf_val = float(probs_np[class_id])
        margin_val = float(probs_np[class_id] - probs_np[second_id])
        conf_pct = conf_val * 100.0
        raw_class = self.class_names[class_id].lower()

        distribution = {
            self.class_names[i]: round(float(probs_np[i] * 100.0), 2)
            for i in range(len(self.class_names))
        }

        q_status = quality_info["status"] if quality_info else "VALID"
        if enforce_quality and q_status in ("FACE_TOO_SMALL", "LOW_QUALITY", "NO_VISIBLE_FACE"):
            label_map = {
                "FACE_TOO_SMALL": "FACE_TOO_SMALL",
                "LOW_QUALITY": "UNCERTAIN",
                "NO_VISIBLE_FACE": "NO_VISIBLE_FACE",
            }
            return {
                "expression": label_map.get(q_status, "UNCERTAIN"),
                "raw_prediction": raw_class,
                "confidence": 0.0,
                "is_confident": False,
                "is_uncertain": True,
                "quality_status": q_status,
                "distribution": distribution,
            }

        # Explicit uncertainty policy:
        # Low-confidence or narrow-margin predictions are explicitly reported as UNCERTAIN
        # rather than silently converted to NEUTRAL or a confident emotion.
        min_conf = max(0.32, float(self.confidence_threshold))
        is_uncertain = (conf_val < min_conf) or (margin_val < 0.05)
        if raw_class in ("sad", "angry", "fear", "disgust"):
            if conf_val < max(0.38, min_conf) or margin_val < 0.05:
                is_uncertain = True

        if is_uncertain and enforce_quality:
            final_class = "UNCERTAIN"
            is_confident = False
        else:
            final_class = raw_class.upper()
            is_confident = not is_uncertain

        return {
            "expression": final_class,
            "raw_prediction": raw_class,
            "confidence": round(conf_pct, 1),
            "is_confident": is_confident,
            "is_uncertain": is_uncertain,
            "quality_status": "UNCERTAIN" if (is_uncertain and q_status == "VALID") else q_status,
            "distribution": distribution,
        }

    def predict_crop(self, crop_bgr, enforce_quality=True):
        """Runs fast in-memory inference on an OpenCV BGR frame crop."""
        if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return {
                "expression": "NO_VISIBLE_FACE" if enforce_quality else "Neutral",
                "raw_prediction": "neutral",
                "confidence": 0.0,
                "is_confident": False,
                "is_uncertain": True,
                "quality_status": "NO_VISIBLE_FACE",
                "distribution": {},
            }
        try:
            import numpy as np

            q_info = self.evaluate_face_quality(crop_bgr)
            if enforce_quality and q_info["status"] == "FACE_TOO_SMALL":
                return {
                    "expression": "FACE_TOO_SMALL",
                    "raw_prediction": "neutral",
                    "confidence": 0.0,
                    "is_confident": False,
                    "is_uncertain": True,
                    "quality_status": "FACE_TOO_SMALL",
                    "distribution": {},
                }
            if enforce_quality and q_info["status"] == "LOW_QUALITY":
                return {
                    "expression": "UNCERTAIN",
                    "raw_prediction": "neutral",
                    "confidence": 0.0,
                    "is_confident": False,
                    "is_uncertain": True,
                    "quality_status": "LOW_QUALITY",
                    "distribution": {},
                }

            gray_48 = q_info.get("_gray_48")
            if gray_48 is None:
                import cv2
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr
                gray_48 = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)

            norm_arr = (gray_48.astype(np.float32) / 127.5) - 1.0
            tensor = torch.from_numpy(norm_arr).unsqueeze(0).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self.model(tensor)
                probabilities = torch.softmax(logits, dim=1).squeeze(0)

            return self._format_Output_from_probs(probabilities, quality_info=q_info, enforce_quality=enforce_quality)
        except Exception:
            return {
                "expression": "UNCERTAIN" if enforce_quality else "Neutral",
                "raw_prediction": "neutral",
                "confidence": 0.0,
                "is_confident": False,
                "is_uncertain": True,
                "quality_status": "ERROR",
                "distribution": {},
            }

    def predict_crops_batch(self, crops_bgr, enforce_quality=True):
        """
        Batched CPU inference for multiple face crops in a single CompactFERNet forward pass.
        Uses direct OpenCV 48x48 resize + contiguous NumPy tensor creation to eliminate PIL overhead.
        Enforces face quality gating by default.
        """
        if not crops_bgr:
            return []
        import numpy as np

        results = [None] * len(crops_bgr)
        valid_indices = []
        valid_arrays = []
        quality_infos = []

        for idx, crop in enumerate(crops_bgr):
            q_info = self.evaluate_face_quality(crop)
            if crop is None or getattr(crop, "size", 0) == 0:
                results[idx] = {
                    "expression": "NO_VISIBLE_FACE" if enforce_quality else "Neutral",
                    "raw_prediction": "neutral",
                    "confidence": 0.0,
                    "is_confident": False,
                    "is_uncertain": True,
                    "quality_status": "NO_VISIBLE_FACE",
                    "distribution": {},
                }
                continue
            if enforce_quality and q_info["status"] == "FACE_TOO_SMALL":
                results[idx] = {
                    "expression": "FACE_TOO_SMALL",
                    "raw_prediction": "neutral",
                    "confidence": 0.0,
                    "is_confident": False,
                    "is_uncertain": True,
                    "quality_status": "FACE_TOO_SMALL",
                    "distribution": {},
                }
                continue
            if enforce_quality and q_info["status"] == "LOW_QUALITY":
                results[idx] = {
                    "expression": "UNCERTAIN",
                    "raw_prediction": "neutral",
                    "confidence": 0.0,
                    "is_confident": False,
                    "is_uncertain": True,
                    "quality_status": "LOW_QUALITY",
                    "distribution": {},
                }
                continue

            gray_48 = q_info.get("_gray_48")
            if gray_48 is None:
                import cv2
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
                gray_48 = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)

            valid_arrays.append((gray_48.astype(np.float32) / 127.5) - 1.0)
            valid_indices.append(idx)
            quality_infos.append(q_info)

        if valid_arrays:
            batch_np = np.stack(valid_arrays, axis=0)[:, None, :, :]
            batch_tensor = torch.from_numpy(batch_np).to(self.device)
            with torch.no_grad():
                logits = self.model(batch_tensor)
                probs_batch = torch.softmax(logits, dim=1)

            for b_i, orig_idx in enumerate(valid_indices):
                results[orig_idx] = self._format_Output_from_probs(
                    probs_batch[b_i],
                    quality_info=quality_infos[b_i],
                    enforce_quality=enforce_quality,
                )

        return results

def test_unseen_samples(model_path="models/best_model.pt", num_per_class=1):
    """Runs inference on genuine unseen images sampled directly from the test split."""
    print("="*65)
    print("STEP 21: REAL UNSEEN IMAGE INFERENCE DEMONSTRATION")
    print("="*65)
    
    predictor = ExpressionPredictor(model_path=model_path, confidence_threshold=0.40)
    test_manifest = "dataset/splits/test.txt"
    
    if not os.path.exists(test_manifest):
        print("Test manifest not found.")
        return
        
    samples_by_class = {}
    with open(test_manifest, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                p, c = parts[0], parts[1]
                if c not in samples_by_class:
                    samples_by_class[c] = []
                if len(samples_by_class[c]) < num_per_class:
                    samples_by_class[c].append(p)
                    
    print(f"{'Image Path':<50} | {'True Label':<10} | {'Predicted':<12} | {'Confidence':<11} | {'Status'}")
    print("-" * 100)
    correct_count = 0
    total_count = 0
    
    for true_cls, paths in sorted(samples_by_class.items()):
        for img_path in paths:
            res = predictor.predict_image(img_path)
            total_count += 1
            is_match = (res["raw_prediction"] == true_cls)
            if is_match:
                correct_count += 1
            status = "MATCH [PASS]" if is_match else "MISMATCH [FAIL]"
            print(f"{os.path.basename(img_path):<50} | {true_cls:<10} | {res['expression']:<12} | {res['confidence']:<6.2f}%    | {status}")
            
    print("-" * 100)
    print(f"Sample Batch Accuracy: {correct_count}/{total_count} ({correct_count/max(1, total_count)*100:.1f}%)")
    print("="*65)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Expression Recognition Inference")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file")
    parser.add_argument("--model", type=str, default="models/best_model.pt", help="Path to saved model")
    parser.add_argument("--threshold", type=float, default=0.40, help="Confidence threshold")
    parser.add_argument("--demo", action="store_true", help="Run demonstration on unseen test samples")
    
    args = parser.parse_args()
    
    if args.demo or args.image is None:
        test_unseen_samples(model_path=args.model)
    else:
        predictor = ExpressionPredictor(model_path=args.model, confidence_threshold=args.threshold)
        result = predictor.predict_image(args.image)
        if "error" in result:
            print(f"\n[ERROR] {result['error']}")
            sys.exit(1)
            
        print("\n" + "="*45)
        print("FACE EXPRESSION INFERENCE RESULT")
        print("="*45)
        print(f"Image:      {result.get('image')}")
        print(f"Expression: {result.get('expression')}")
        print(f"Confidence: {result.get('confidence')} %")
        if not result.get("is_confident"):
            print("Status:     [LOW CONFIDENCE - UNRELIABLE PREDICTION]")
        print("\nProbability Distribution:")
        for expr, p in result.get("distribution", {}).items():
            bar = "#" * int(p // 5)
            print(f"  {expr:<10} [{bar:<20}] {p:>5.1f}%")
        print("="*45)
