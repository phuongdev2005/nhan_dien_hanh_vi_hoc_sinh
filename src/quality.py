from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageOps


def inspect_boxes(boxes, classes):
    notes = {}
    if any(classes[c]["name"] == "sleeping" for c, *_ in boxes):
        notes["sleeping"] = "Kiểm tra nhãn Ngủ gật, dễ nhầm với cúi đầu viết bài."
    if any(classes[c]["name"] == "looking_front" for c, *_ in boxes):
        notes["looking_front"] = "Kiểm tra xem học sinh có thực sự nhìn về phía bảng."
    bounds = []
    for c, x, y, w, h in boxes:
        x1, x2, y1, y2 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
        if min(x1, y1) < -1e-5 or max(x2, y2) > 1.00001:
            notes["edge"] = "Khung vượt mép ảnh."
        bounds.append((c, x1, x2, y1, y2, w * h))
    for (a, l1, r1, t1, b1, area1), (b, l2, r2, t2, b2, area2) in combinations(bounds, 2):
        intersection = max(0, min(r1, r2) - max(l1, l2)) * max(0, min(b1, b2) - max(t1, t2))
        if intersection and intersection >= 0.8 * (area1 + area2 - intersection):
            notes["overlap"] = f"Khung chồng ≥ 80% IoU ({classes[a]['label']}, {classes[b]['label']})."
            if a != b:
                break
    return notes


class SimilarityIndex:
    """dHash 64 bit. Nếu khác ≤ 4 bit thì ít nhất một trong 5 đoạn giống nhau."""

    def __init__(self):
        self.bands = defaultdict(list)
        self.samples = {}

    def inspect(self, image, index):
        gray = ImageOps.exif_transpose(image).convert("L")
        gray.thumbnail((640, 640))
        pixels = np.asarray(gray)
        mean = pixels.mean()
        sharpness = cv2.Laplacian(pixels, cv2.CV_64F).var()
        notes = {}
        if mean < 40:
            notes["dark"] = f"Ảnh tối (độ sáng {mean:.0f}/255)."
        elif mean > 215:
            notes["bright"] = f"Ảnh sáng mạnh (độ sáng {mean:.0f}/255)."
        if sharpness < 60:
            notes["blur"] = f"Có thể bị mờ (phương sai Laplacian {sharpness:.1f})."

        small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        fingerprint = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        sample = np.asarray(gray.resize((32, 32)), dtype=np.int16)
        keys = [(shift, fingerprint >> shift & 8191) for shift in range(0, 64, 13)]
        seen = set()
        for key in keys:
            for other in self.bands[key]:
                if other in seen:
                    continue
                seen.add(other)
                previous, reference = self.samples[other]
                if (fingerprint ^ previous).bit_count() <= 4 and np.abs(sample - reference).mean() <= 10:
                    return notes, other
        self.samples[index] = fingerprint, sample
        for key in keys:
            self.bands[key].append(index)
        return notes, None
