import gc
import os
import re
import shutil
import urllib.request

import cv2 as cv
import numpy as np

from yoloDetection import detectObject

CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
INP_WIDTH = 416
INP_HEIGHT = 416


def ensure_weights(local_path: str, env_var: str) -> str:
    """Ensure model weights exist locally, downloading from env_var URL if configured."""
    if os.path.exists(local_path):
        return local_path

    url = os.environ.get(env_var, "").strip()
    if not url:
        try:
            import streamlit as st
            url = str(st.secrets.get(env_var, "")).strip()
        except Exception:
            url = ""

    if url:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        urllib.request.urlretrieve(url, local_path)
        return local_path

    raise FileNotFoundError(
        f"Missing model weights: {local_path}. "
        f"Place the file locally or set {env_var} in Streamlit secrets/environment."
    )


def ensure_all_weights(base_dir: str = "."):
    """Ensure both YOLOv3 weight files exist locally or download via Secrets/env."""
    ensure_weights(
        os.path.join(base_dir, "yolov3model", "yolov3.weights"),
        "YOLO_WEIGHTS_URL",
    )
    ensure_weights(
        os.path.join(base_dir, "Models", "yolov3-obj_2400.weights"),
        "HELMET_WEIGHTS_URL",
    )


def _load_coco_net(base_dir: str = "."):
    coco_labels_path = os.path.join(base_dir, "yolov3model", "yolov3-labels")
    coco_cfg_path = os.path.join(base_dir, "yolov3model", "yolov3.cfg")
    coco_weights_path = ensure_weights(
        os.path.join(base_dir, "yolov3model", "yolov3.weights"),
        "YOLO_WEIGHTS_URL",
    )
    with open(coco_labels_path, "r", encoding="utf-8") as f:
        coco_labels = f.read().strip().split("\n")

    coco_net = cv.dnn.readNetFromDarknet(coco_cfg_path, coco_weights_path)
    coco_net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    coco_net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    coco_all_layers = coco_net.getLayerNames()
    coco_out_layers = [
        coco_all_layers[int(i) - 1]
        for i in np.array(coco_net.getUnconnectedOutLayers()).flatten()
    ]
    return coco_net, coco_out_layers, coco_labels


def _load_helmet_net(base_dir: str = "."):
    helmet_names_path = os.path.join(base_dir, "Models", "obj.names")
    helmet_cfg_path = os.path.join(base_dir, "Models", "yolov3-obj.cfg")
    helmet_weights_path = ensure_weights(
        os.path.join(base_dir, "Models", "yolov3-obj_2400.weights"),
        "HELMET_WEIGHTS_URL",
    )
    with open(helmet_names_path, "r", encoding="utf-8") as f:
        helmet_classes = f.read().rstrip("\n").split("\n")

    helmet_net = cv.dnn.readNetFromDarknet(helmet_cfg_path, helmet_weights_path)
    helmet_net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    helmet_net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    helmet_all_layers = helmet_net.getLayerNames()
    helmet_out_layers = [
        helmet_all_layers[int(i) - 1]
        for i in np.array(helmet_net.getUnconnectedOutLayers()).flatten()
    ]
    return helmet_net, helmet_out_layers, helmet_classes


def load_ocr_engine():
    """Initialize RapidOCR, EasyOCR, or PyTesseract depending on availability."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        return ("rapidocr", RapidOCR())
    except Exception:
        pass

    try:
        import easyocr
        return ("easyocr", easyocr.Reader(["en"], gpu=False))
    except Exception:
        pass

    try:
        import pytesseract as tess
        tess_cmd = shutil.which("tesseract")
        if not tess_cmd:
            for path in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ):
                if os.path.exists(path):
                    tess_cmd = path
                    break
        if tess_cmd:
            tess.pytesseract.tesseract_cmd = tess_cmd
            return ("tesseract", tess)
    except Exception:
        pass

    return (None, None)


def _clean_plate_text(raw_text: str) -> str:
    text = re.sub(r"[^A-Z0-9 -]", " ", (raw_text or "").upper())
    return re.sub(r"\s+", " ", text).strip(" -")


def _score_plate_candidate(cleaned_text: str, y_center_ratio: float, ocr_conf: float) -> float:
    compact = re.sub(r"[^A-Z0-9]", "", cleaned_text)
    if len(compact) < 4 or len(compact) > 12:
        return -1.0
    if not any(ch.isdigit() for ch in compact):
        return -1.0

    score = float(ocr_conf) * 2.0
    has_alpha = any(ch.isalpha() for ch in compact)
    has_digit = any(ch.isdigit() for ch in compact)
    if has_alpha and has_digit:
        score += 3.5
    if 6 <= len(compact) <= 10:
        score += 2.0
    if re.match(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$", compact):
        score += 5.0
    elif re.match(r"^[A-Z0-9]{5,10}$", compact) and has_alpha and has_digit:
        score += 1.5
    if y_center_ratio >= 0.25:
        score += 1.0
    return score


def _find_plate_regions(img: np.ndarray):
    h, w = img.shape[:2]
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    candidates = []

    for cascade_name in (
        "haarcascade_russian_plate_number.xml",
        "haarcascade_license_plate_rus_16stages.xml",
    ):
        cascade_path = os.path.join(cv.data.haarcascades, cascade_name)
        if not os.path.exists(cascade_path):
            continue
        cascade = cv.CascadeClassifier(cascade_path)
        for src in (gray, clahe):
            rects = cascade.detectMultiScale(src, scaleFactor=1.1, minNeighbors=3, minSize=(40, 15))
            for (x, y, rw, rh) in rects:
                pad_x, pad_y = int(rw * 0.15), int(rh * 0.2)
                candidates.append((
                    max(0, x - pad_x),
                    max(0, y - pad_y),
                    min(w, x + rw + pad_x),
                    min(h, y + rh + pad_y),
                    True,
                ))

    blurred = cv.bilateralFilter(gray, 11, 17, 17)
    edges = cv.Canny(blurred, 30, 200)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (15, 5))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv.contourArea, reverse=True)[:25]
    for cnt in contours:
        x, y, rw, rh = cv.boundingRect(cnt)
        if rh <= 0 or rw < 40 or rh < 15:
            continue
        aspect = rw / float(rh)
        area_ratio = (rw * rh) / float(max(1, w * h))
        if 1.3 <= aspect <= 6.5 and 0.002 <= area_ratio <= 0.18:
            pad_x, pad_y = int(rw * 0.08), int(rh * 0.15)
            candidates.append((
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(w, x + rw + pad_x),
                min(h, y + rh + pad_y),
                True,
            ))

    unique = []
    for box in candidates:
        if not any(
            abs(box[0] - u[0]) < 15 and abs(box[1] - u[1]) < 15
            and abs(box[2] - u[2]) < 15 and abs(box[3] - u[3]) < 15
            for u in unique
        ):
            unique.append(box)
        if len(unique) >= 10:
            break

    unique.append((0, int(h * 0.35), w, h, False))
    unique.append((0, 0, w, h, False))
    return unique


def _run_ocr_items(engine_name: str, engine_obj, crop_bgr: np.ndarray):
    ch, cw = crop_bgr.shape[:2]
    scale = 2.0 if min(ch, cw) < 140 else 1.0
    proc = (
        cv.resize(crop_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
        if scale > 1.0
        else crop_bgr
    )
    items = []

    if engine_name == "rapidocr":
        res, _ = engine_obj(proc)
        if res:
            for box, text, conf in res:
                xs = [p[0] / scale for p in box]
                ys = [p[1] / scale for p in box]
                items.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text, float(conf)))
    elif engine_name == "easyocr":
        res = engine_obj.readtext(proc)
        for box, text, conf in res:
            xs = [p[0] / scale for p in box]
            ys = [p[1] / scale for p in box]
            items.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text, float(conf)))
    elif engine_name == "tesseract":
        gray = cv.cvtColor(proc, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        cfg = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "
        for variant in (gray, thresh):
            raw = engine_obj.image_to_string(variant, lang="eng", config=cfg)
            cleaned = _clean_plate_text(raw)
            if cleaned:
                items.append((0, 0, cw, ch, cleaned, 0.7))

    return items


def detect_and_read_plate(image_bgr: np.ndarray, draw_on: np.ndarray, ocr_engine):
    engine_name, engine_obj = ocr_engine
    if engine_name is None:
        return None, "No OCR engine available. Install rapidocr-onnxruntime."

    h, w = image_bgr.shape[:2]
    best = None

    for (x1, y1, x2, y2, is_tight) in _find_plate_regions(image_bgr):
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        variants = [crop]
        if is_tight:
            gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
            enhanced = cv.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
            variants.append(cv.cvtColor(enhanced, cv.COLOR_GRAY2BGR))

        for var in variants:
            items = _run_ocr_items(engine_name, engine_obj, var)
            if not items:
                continue

            for (bx1, by1, bx2, by2, raw_text, conf) in items:
                cleaned = _clean_plate_text(raw_text)
                if not cleaned:
                    continue
                abs_box = (x1 + bx1, y1 + by1, x1 + bx2, y1 + by2)
                y_ratio = ((abs_box[1] + abs_box[3]) / 2.0) / float(max(1, h))
                sc = _score_plate_candidate(cleaned, y_ratio, conf)
                if sc > 0 and (best is None or sc > best[0]):
                    best = (sc, cleaned, abs_box)

            if is_tight and 2 <= len(items) <= 4:
                ordered = sorted(items, key=lambda it: (it[1], it[0]))
                joined = _clean_plate_text(" ".join(it[4] for it in ordered))
                avg_conf = sum(it[5] for it in ordered) / len(ordered)
                y_ratio = ((y1 + y2) / 2.0) / float(max(1, h))
                sc = _score_plate_candidate(joined, y_ratio, avg_conf)
                if sc > 0 and (best is None or sc > best[0]):
                    best = (sc, joined, (x1, y1, x2, y2))

            if not is_tight and len(items) >= 2:
                for idx_a in range(len(items)):
                    ax1, ay1, ax2, ay2, atxt, aconf = items[idx_a]
                    ah = max(1, ay2 - ay1)
                    for idx_b in range(len(items)):
                        if idx_a == idx_b:
                            continue
                        bx1, by1, bx2, by2, btxt, bconf = items[idx_b]
                        if by1 >= ay1 and (by1 - ay2) <= ah * 1.6:
                            horiz_overlap = min(ax2, bx2) - max(ax1, bx1)
                            if horiz_overlap > -max(ax2 - ax1, bx2 - bx1) * 0.35:
                                joined = _clean_plate_text(f"{atxt} {btxt}")
                                abs_box = (
                                    x1 + min(ax1, bx1),
                                    y1 + min(ay1, by1),
                                    x1 + max(ax2, bx2),
                                    y1 + max(ay2, by2),
                                )
                                y_ratio = ((abs_box[1] + abs_box[3]) / 2.0) / float(max(1, h))
                                sc = _score_plate_candidate(joined, y_ratio, (aconf + bconf) / 2.0)
                                if sc > 0 and (best is None or sc > best[0]):
                                    best = (sc, joined, abs_box)

        if best is not None and is_tight and best[0] >= 8.0:
            break

    if best is None:
        return None, f"Could not read a clear license plate (OCR: {engine_name}).", None

    _, plate_text, (px1, py1, px2, py2) = best
    px1_c, py1_c = max(0, px1 - 6), max(0, py1 - 6)
    px2_c, py2_c = min(w, px2 + 6), min(h, py2 + 6)
    plate_crop = image_bgr[py1_c:py2_c, px1_c:px2_c].copy()
    cv.rectangle(draw_on, (px1, py1), (px2, py2), (0, 255, 0), 2)
    cv.putText(draw_on, plate_text, (px1, max(20, py1 - 8)), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    return plate_text, engine_name, plate_crop


def detect_bike_only(image_bgr: np.ndarray, base_dir: str = "."):
    """Stage 1: Detect motorbike and person using COCO YOLOv3 (low-memory)."""
    h, w = image_bgr.shape[:2]
    bike_frame = image_bgr.copy()
    coco_net, coco_out_layers, coco_labels = _load_coco_net(base_dir)
    try:
        bike_frame, bike_found = detectObject(
            coco_net,
            coco_out_layers,
            h,
            w,
            bike_frame,
            (0, 255, 0),
            coco_labels,
            0,
        )
    finally:
        del coco_net
        gc.collect()
    return {
        "bike_detected": bike_found == 1,
        "bike_image": bike_frame,
    }


def detect_helmet_only(image_bgr: np.ndarray, base_dir: str = ".", ocr_engine=None, helmet_conf_threshold: float = 0.90):
    """Stage 2: Detect helmet compliance and run license plate OCR if missing (low-memory)."""
    h, w = image_bgr.shape[:2]
    result_frame = image_bgr.copy()
    helmet_net, helmet_out_layers, helmet_classes = _load_helmet_net(base_dir)
    try:
        blob = cv.dnn.blobFromImage(result_frame, 1 / 255.0, (INP_WIDTH, INP_HEIGHT), [0, 0, 0], 1, crop=False)
        helmet_net.setInput(blob)
        outs = helmet_net.forward(helmet_out_layers)
        t, _ = helmet_net.getPerfProfile()
        inference_ms = t * 1000.0 / cv.getTickFrequency()
    finally:
        del helmet_net
        gc.collect()

    class_ids, confidences, boxes = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf > CONF_THRESHOLD:
                cx = int(detection[0] * w)
                cy = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)
                left = int(cx - bw / 2)
                top = int(cy - bh / 2)
                class_ids.append(class_id)
                confidences.append(conf)
                boxes.append([left, top, bw, bh])

    indices = cv.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)
    helmet_verified = False
    best_helmet_conf = 0.0

    for i in np.array(indices).flatten():
        i = int(i)
        left, top, bw, bh = boxes[i]
        conf = confidences[i]
        label_name = helmet_classes[class_ids[i]]
        if label_name == "Helmet":
            best_helmet_conf = max(best_helmet_conf, conf)
        if label_name == "Helmet" and conf >= helmet_conf_threshold:
            helmet_verified = True
            label = f"{label_name}: {conf:.2f}"
            label_size, base_line = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y_pos = max(top, label_size[1])
            cv.rectangle(
                result_frame,
                (left, y_pos - round(1.5 * label_size[1])),
                (left + round(1.3 * label_size[0]), y_pos + base_line),
                (255, 255, 255),
                cv.FILLED,
            )
            cv.putText(result_frame, label, (left, y_pos), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    plate_text = None
    ocr_info = ""
    plate_crop = None
    if not helmet_verified:
        cv.putText(result_frame, "Helmet Not detected", (10, 35), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
        if ocr_engine is None:
            ocr_engine = load_ocr_engine()
        plate_text, ocr_info, plate_crop = detect_and_read_plate(image_bgr, result_frame, ocr_engine)

    return {
        "helmet_detected": helmet_verified,
        "helmet_conf": best_helmet_conf,
        "plate_text": plate_text,
        "ocr_info": ocr_info,
        "plate_crop": plate_crop,
        "inference_ms": inference_ms,
        "result_image": result_frame,
    }


def analyze_image(image_bgr: np.ndarray, base_dir: str = ".", ocr_engine=None, helmet_conf_threshold: float = 0.90):
    """Run full bike/person -> helmet -> license plate OCR pipeline sequentially."""
    stage1 = detect_bike_only(image_bgr, base_dir)
    if not stage1["bike_detected"]:
        return {
            "bike_detected": False,
            "helmet_detected": False,
            "helmet_conf": 0.0,
            "plate_text": None,
            "ocr_info": "Skipped (no motorbike/rider detected).",
            "plate_crop": None,
            "inference_ms": 0.0,
            "bike_image": stage1["bike_image"],
            "result_image": stage1["bike_image"],
        }

    stage2 = detect_helmet_only(image_bgr, base_dir, ocr_engine, helmet_conf_threshold=helmet_conf_threshold)
    return {
        "bike_detected": True,
        "helmet_detected": stage2["helmet_detected"],
        "helmet_conf": stage2["helmet_conf"],
        "plate_text": stage2["plate_text"],
        "ocr_info": stage2["ocr_info"],
        "plate_crop": stage2["plate_crop"],
        "inference_ms": stage2["inference_ms"],
        "bike_image": stage1["bike_image"],
        "result_image": stage2["result_image"],
    }
