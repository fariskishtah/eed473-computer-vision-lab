"""
EED473 Computer Vision Lab — Flask Backend
Runs Computer Vision algorithms using OpenCV and serves results to the frontend.
"""

import os
import uuid
import traceback

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, render_template


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "static", "results")
MAX_CONTENT = 16 * 1024 * 1024  # 16 MB

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _uid():
    """Generate short unique ID for result filenames."""
    return uuid.uuid4().hex[:12]


def _read_image(file_storage):
    """
    Convert uploaded image file into OpenCV BGR image.
    Flask receives the file as bytes, OpenCV needs it as NumPy array.
    """
    if file_storage is None:
        raise ValueError("No image file provided.")

    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not decode image. Please upload a valid image file.")

    return img


def _save_result(img, prefix):
    """
    Save output image into static/results and return its URL and filename.
    """
    filename = f"{prefix}_{_uid()}.jpg"
    filepath = os.path.join(RESULT_DIR, filename)

    ok = cv2.imwrite(filepath, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Failed to save result image.")

    result_url = f"/static/results/{filename}"
    return result_url, filename


def _ok(data):
    """Return successful JSON response."""
    data["ok"] = True
    return jsonify(data)


def _err(message, code=400):
    """Return error JSON response."""
    return jsonify({
        "ok": False,
        "error": message
    }), code


def _require_single(req):
    """Read one uploaded image named 'image'."""
    file = req.files.get("image")
    if not file:
        raise ValueError("No image provided.")
    return _read_image(file)


def _require_dual(req):
    """Read two uploaded images named 'image1' and 'image2'."""
    file1 = req.files.get("image1")
    file2 = req.files.get("image2")

    if not file1 or not file2:
        raise ValueError("Both image1 and image2 are required.")

    return _read_image(file1), _read_image(file2)


def _handle_exception(e):
    """Print backend error and return clean JSON error to frontend."""
    traceback.print_exc()
    return _err(str(e))


# ─────────────────────────────────────────────
# WEB ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve main frontend page."""
    return render_template("index.html")


@app.route("/download/<path:filename>")
def download(filename):
    """Download result image."""
    return send_from_directory(RESULT_DIR, filename, as_attachment=True)


# ─────────────────────────────────────────────
# 01 — K-MEANS SEGMENTATION
# ─────────────────────────────────────────────

@app.route("/api/kmeans", methods=["POST"])
def api_kmeans():
    """
    Segment image using K-Means clustering.

    Each pixel is treated as a color vector [B, G, R].
    K-Means groups pixels into K color clusters.
    """
    try:
        img = _require_single(request)

        K = int(request.form.get("k", 4))
        K = max(2, min(12, K))

        # Convert image from H x W x 3 into N x 3 pixel list
        pixels = img.reshape((-1, 3)).astype(np.float32)

        # Stop after 20 iterations or when accuracy reaches 1.0
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            20,
            1.0
        )

        compactness, labels, centers = cv2.kmeans(
            pixels,
            K,
            None,
            criteria,
            5,
            cv2.KMEANS_RANDOM_CENTERS
        )

        centers_u8 = np.uint8(centers)

        # Replace each pixel by its cluster center color
        segmented = centers_u8[labels.flatten()]
        segmented = segmented.reshape(img.shape)

        result_url, result_file = _save_result(segmented, "kmeans")

        clusters = []
        for i, c in enumerate(centers_u8):
            clusters.append({
                "id": int(i),
                "R": int(c[2]),
                "G": int(c[1]),
                "B": int(c[0])
            })

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "K": K,
            "compactness": round(float(compactness), 2),
            "clusters": clusters
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 02 — MEAN SHIFT SEGMENTATION
# ─────────────────────────────────────────────

@app.route("/api/meanshift", methods=["POST"])
def api_meanshift():
    """
    Segment image using Mean Shift filtering.

    Mean Shift groups nearby pixels based on spatial distance and color similarity.
    Unlike K-Means, it does not require choosing number of clusters.
    """
    try:
        img = _require_single(request)

        sp = int(request.form.get("sp", 20))
        sr = int(request.form.get("sr", 40))

        sp = max(5, min(50, sp))
        sr = max(10, min(80, sr))

        shifted = cv2.pyrMeanShiftFiltering(img, sp=sp, sr=sr)

        # Estimate number of regions roughly
        small = cv2.resize(shifted, (200, 200))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        num_labels, _ = cv2.connectedComponents(bw)
        regions = max(1, int(num_labels - 1))

        result_url, result_file = _save_result(shifted, "meanshift")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "sp": sp,
            "sr": sr,
            "regions": regions
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 03 — GAUSSIAN PYRAMID
# ─────────────────────────────────────────────

@app.route("/api/pyramid", methods=["POST"])
def api_pyramid():
    """
    Build Gaussian pyramid.

    Each level is blurred and downsampled by factor of 2.
    """
    try:
        img = _require_single(request)

        levels = int(request.form.get("levels", 5))
        levels = max(2, min(7, levels))

        pyramid = [img]

        for _ in range(levels - 1):
            last = pyramid[-1]

            if last.shape[0] < 2 or last.shape[1] < 2:
                break

            down = cv2.pyrDown(last)
            pyramid.append(down)

        # Create one vertical canvas showing all pyramid levels
        max_width = pyramid[0].shape[1]
        strips = []

        for level_img in pyramid:
            h, w = level_img.shape[:2]
            pad_right = max_width - w

            strip = cv2.copyMakeBorder(
                level_img,
                0,
                0,
                0,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(25, 25, 25)
            )

            strip = cv2.copyMakeBorder(
                strip,
                0,
                3,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(60, 60, 60)
            )

            strips.append(strip)

        canvas = np.vstack(strips)

        sizes = []
        for i, p in enumerate(pyramid):
            sizes.append({
                "level": int(i),
                "w": int(p.shape[1]),
                "h": int(p.shape[0])
            })

        result_url, result_file = _save_result(canvas, "pyramid")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "levels": len(pyramid),
            "sizes": sizes
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 04 — CANNY EDGE DETECTION
# ─────────────────────────────────────────────

@app.route("/api/canny", methods=["POST"])
def api_canny():
    """
    Detect edges using Canny.

    The image is converted to grayscale, blurred to reduce noise,
    then Canny detects strong intensity changes.
    """
    try:
        img = _require_single(request)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Auto thresholds using median intensity
        median = float(np.median(gray))
        sigma = 0.33

        low = int(max(0, (1.0 - sigma) * median))
        high = int(min(255, (1.0 + sigma) * median))

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, low, high)

        edge_pixels = int(np.count_nonzero(edges))
        total_pixels = int(edges.size)
        density = round(100.0 * edge_pixels / total_pixels, 2)

        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        result_url, result_file = _save_result(edges_bgr, "canny")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "low": low,
            "high": high,
            "density": density
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 05 — HARRIS CORNER DETECTION
# ─────────────────────────────────────────────

@app.route("/api/harris", methods=["POST"])
def api_harris():
    """
    Detect corners using Harris Corner Detector.

    Corners are points where intensity changes strongly in two directions.
    """
    try:
        img = _require_single(request)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_f32 = np.float32(gray)

        harris = cv2.cornerHarris(
            gray_f32,
            blockSize=2,
            ksize=3,
            k=0.04
        )

        threshold = 0.01 * harris.max()
        corners = np.argwhere(harris > threshold)
        total = int(len(corners))

        result = img.copy()

        shown_points = []

        if len(corners) > 0:
            responses = harris[corners[:, 0], corners[:, 1]]
            order = np.argsort(-responses)
            corners = corners[order]

            # Simple non-maximum suppression
            for pt in corners:
                keep = True

                for old in shown_points:
                    if np.linalg.norm(pt - old) < 10:
                        keep = False
                        break

                if keep:
                    shown_points.append(pt)

                if len(shown_points) >= 1000:
                    break

            # Draw red circles on corners
            for pt in shown_points:
                y, x = int(pt[0]), int(pt[1])
                cv2.circle(result, (x, y), 4, (0, 0, 255), -1)

        result_url, result_file = _save_result(result, "harris")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "total": total,
            "shown": int(len(shown_points))
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 06 — ORB FEATURE MATCHING
# ─────────────────────────────────────────────

@app.route("/api/orb", methods=["POST"])
def api_orb():
    """
    Match features between two images using ORB.

    ORB detects keypoints and binary descriptors.
    BFMatcher compares descriptors using Hamming distance.
    Lowe ratio test removes ambiguous matches.
    RANSAC estimates homography and filters outliers.
    """
    try:
        ref, query = _require_dual(request)

        orb = cv2.ORB_create(nfeatures=2000)

        kp1, des1 = orb.detectAndCompute(ref, None)
        kp2, des2 = orb.detectAndCompute(query, None)

        kp_ref = len(kp1) if kp1 is not None else 0
        kp_query = len(kp2) if kp2 is not None else 0

        good = []
        inliers = 0

        if (
            des1 is not None and
            des2 is not None and
            kp_ref >= 2 and
            kp_query >= 2
        ):
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = matcher.knnMatch(des1, des2, k=2)

            for pair in matches:
                if len(pair) == 2:
                    m, n = pair

                    # Lowe's ratio test
                    if m.distance < 0.75 * n.distance:
                        good.append(m)

            if len(good) >= 4:
                src_pts = np.float32(
                    [kp1[m.queryIdx].pt for m in good]
                ).reshape(-1, 1, 2)

                dst_pts = np.float32(
                    [kp2[m.trainIdx].pt for m in good]
                ).reshape(-1, 1, 2)

                _, mask = cv2.findHomography(
                    src_pts,
                    dst_pts,
                    cv2.RANSAC,
                    5.0
                )

                if mask is not None:
                    inliers = int(mask.sum())

            match_img = cv2.drawMatches(
                ref,
                kp1,
                query,
                kp2,
                good[:200],
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

        else:
            # Fallback: show images side by side if no features are found
            h = max(ref.shape[0], query.shape[0])

            ref_pad = cv2.copyMakeBorder(
                ref,
                0,
                h - ref.shape[0],
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

            query_pad = cv2.copyMakeBorder(
                query,
                0,
                h - query.shape[0],
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

            match_img = np.hstack([ref_pad, query_pad])

        result_url, result_file = _save_result(match_img, "orb")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "kp_ref": int(kp_ref),
            "kp_query": int(kp_query),
            "good_matches": int(len(good)),
            "inliers": int(inliers)
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# 07 — STEREO DEPTH ESTIMATION
# ─────────────────────────────────────────────

@app.route("/api/stereo", methods=["POST"])
def api_stereo():
    """
    Estimate depth from two stereo images.

    StereoSGBM computes disparity.
    Depth is estimated using:
    Z = f * B / d
    """
    try:
        left, right = _require_dual(request)

        # Make both images same size
        h = min(left.shape[0], right.shape[0])
        w = min(left.shape[1], right.shape[1])

        left = cv2.resize(left, (w, h))
        right = cv2.resize(right, (w, h))

        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        num_disp = 64  # must be divisible by 16
        block = 11

        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=block,
            P1=8 * 3 * block ** 2,
            P2=32 * 3 * block ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        disparity = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0

        # Approximate depth calculation
        FOCAL = 800.0       # pixels
        BASELINE = 0.12     # meters

        valid = disparity > 1.0

        depth = np.zeros_like(disparity, dtype=np.float32)
        depth[valid] = (FOCAL * BASELINE) / disparity[valid]

        valid_pct = round(100.0 * float(valid.sum()) / float(valid.size), 1)

        if valid.any():
            depth_min = round(float(depth[valid].min()), 2)
            depth_max = round(float(depth[valid].max()), 2)
        else:
            depth_min = 0.0
            depth_max = 0.0

        # Visualize disparity as colored depth map
        disp_vis = cv2.normalize(
            disparity,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
            cv2.CV_8U
        )

        color_map = cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO)

        result_url, result_file = _save_result(color_map, "stereo")

        return _ok({
            "result_url": result_url,
            "result_file": result_file,
            "depth_min": depth_min,
            "depth_max": depth_max,
            "valid_pct": valid_pct
        })

    except Exception as e:
        return _handle_exception(e)


# ─────────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )