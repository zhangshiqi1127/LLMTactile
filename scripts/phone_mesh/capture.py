"""Prepare object-only images and estimate cameras using classical SfM."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


def segment(img, threshold):
    b, _, r = cv2.split(img)
    contrast = cv2.GaussianBlur(cv2.subtract(r, b), (5, 5), 1)
    fg = (contrast > threshold).astype("uint8")
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("No color foreground. Supply an object mask.")
    mask = cv2.drawContours(
        np.zeros_like(fg), [max(contours, key=cv2.contourArea)], -1, 255, -1
    )
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (21, 21))
    )


def enhance(img):
    mono = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grey = cv2.createCLAHE(clipLimit=4, tileGridSize=(12, 18)).apply(mono)
    return cv2.addWeighted(grey, 1.5, cv2.GaussianBlur(grey, (0, 0), 4), -0.5, 0)


def clean_mask(mask):
    radius = round(mask.shape[1] * 0.032)
    m = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    core = cv2.distanceTransform(m, cv2.DIST_L2, 5) > radius
    d = cv2.distanceTransform((~core).astype("uint8"), cv2.DIST_L2, 5)
    return np.where(d[1:-1, 1:-1] <= radius, mask, 0)


def prepare(config, inputs, work):
    for folder in (
        "rgb",
        "masks",
        "sfm/photo",
        "sfm/video",
        "interior/photo",
        "interior/video",
    ):
        (work / folder).mkdir(parents=True, exist_ok=True)
    hold = config["holdout"]

    def samples():
        for name in config["photos"]:
            yield Path(name).stem, "photo", cv2.imread(str(inputs / name))
        cap = cv2.VideoCapture(str(inputs / config["video"]))
        frames = set(config["frames"]) | {int(n[1:]) for n in hold if n.startswith("v")}
        for i in range(max(frames) + 1):
            if not cap.grab():
                raise ValueError(f"Missing video frame {i}")
            if i in frames:
                yield f"v{i:04d}", "video", cap.retrieve()[1]
        cap.release()

    def save(sample):
        name, kind, img = sample
        if img is None:
            raise ValueError(f"Unable to read {name}")
        mask_file = inputs / "masks" / f"{name}.png"
        mask = (
            cv2.imread(str(mask_file), 0)
            if mask_file.exists()
            else segment(img, config["red_minus_blue"][kind])
        )
        if mask is not None:
            mask = ((mask > 127) * 255).astype(np.uint8)
        if mask is None or mask.shape != img.shape[:2] or cv2.countNonZero(mask) == 0:
            raise ValueError(f"Check mask for {name}")
        cv2.imwrite(str(work / f"rgb/{name}.png"), img)
        silhouette = clean_mask(mask) if not mask_file.exists() else mask
        if cv2.countNonZero(silhouette) == 0:
            raise ValueError(f"Empty silhouette for {name}")
        cv2.imwrite(str(work / f"masks/{name}.png"), silhouette)
        if name not in hold:
            grey = enhance(img)
            interior = cv2.erode(mask, np.ones((31, 31), np.uint8))
            cv2.imwrite(str(work / "sfm" / kind / f"{name}.png"), grey)
            cv2.imwrite(str(work / "interior" / kind / f"{name}.png.png"), interior)
        overlay = img.copy()
        overlay[silhouette == 0] //= 3
        tile = cv2.resize(overlay, (116, 188))
        cv2.putText(
            tile,
            name,
            (2, 17),
            0,
            0.5,
            (0, 255, 255) if name in hold else (255, 255, 255),
            1,
            16,
        )
        return tile

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as pool:
        tiles = list(pool.map(save, samples()))
    tiles += [tiles[0] * 0] * (-len(tiles) % 10)
    cv2.imwrite(
        str(work / "masks.jpg"),
        np.vstack([np.hstack(tiles[i : i + 10]) for i in range(0, len(tiles), 10)]),
    )


def map_train(work):
    db = work / "sfm.db"
    if db.exists():
        raise FileExistsError("Use a new work directory for a new capture")
    else:
        reader = pc.ImageReaderOptions(
            camera_model="SIMPLE_PINHOLE", mask_path=work / "interior"
        )
        extract = pc.FeatureExtractionOptions(num_threads=10)
        extract.sift.max_num_features = 4000
        pc.extract_features(
            db,
            work / "sfm",
            camera_mode=pc.CameraMode.PER_FOLDER,
            reader_options=reader,
            extraction_options=extract,
            device=pc.Device.cpu,
        )
        matching = pc.FeatureMatchingOptions(num_threads=14)
        matching.sift.max_ratio = 0.82
        pc.match_exhaustive(db, matching_options=matching, device=pc.Device.cpu)
    options = pc.IncrementalPipelineOptions(
        num_threads=10, random_seed=17, min_model_size=3, min_num_matches=12
    )
    options.mapper.abs_pose_min_num_inliers = 14
    options.mapper.init_min_num_inliers = 50
    options.mapper.init_min_tri_angle = 10.0
    options.mapper.abs_pose_min_inlier_ratio = 0.12
    (work / "sparse").mkdir(exist_ok=True)
    models = pc.incremental_mapping(db, work / "sfm", work / "sparse", options)
    for i, m in models.items():
        print(i, m.summary(), m.cameras, sorted(im.name for im in m.images.values()))
