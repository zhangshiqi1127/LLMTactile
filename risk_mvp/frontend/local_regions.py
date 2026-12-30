"""从带噪点云提出局部壁段。只描述几何，不决定手型、接触分工或抓姿优先级。"""
import numpy as np

from risk_mvp.frontend import api, surface_check


def regions(obs):
    """返回世界坐标下的连续局部壁段，单位为米。axis 正负无内外含义。

    center 为壁段局部中面点。沿高度变化 dz 时，邻近中面在水平方向
    约移动 axis * slope * dz。span 是局部横向厚度估计，低于测量
    分辨率时只代表带噪表面宽度，不能直接当成精确闭合距离。
    """
    obj = surface_check.surface(obs)
    points = obj.points
    noise = api.POINT_NOISE_M
    radius = max(9 * noise, 7 * obj.pitch)
    # 分散邻域中心，避免把采样密度高的某一面重复计作许多机会。
    cells = np.floor((points - points.min(0)) / (0.6 * radius)).astype(int)
    _, starts = np.unique(cells, axis=0, return_index=True)
    if len(starts) > 512:
        starts = starts[np.linspace(0, len(starts) - 1, 512).astype(int)]
    local = obj.tree.query_ball_point(points[starts], radius)
    patches = []
    for ids in local:
        if len(ids) < 16:
            continue
        xyz = points[ids]
        center = xyz.mean(0)
        diff = xyz - center
        vals, vec = np.linalg.eigh(diff.T @ diff / len(ids))
        normal = vec[:, 0]
        scale = np.linalg.norm(normal[:2])
        # 排除水平盖面、孤立线段和棱角处互不相干的两张面。
        if scale < 0.55 or vals[1] < noise**2 or vals[0] >= 0.5 * vals[1]:
            continue
        axis = np.array([normal[0], normal[1], 0.0]) / scale
        tangent = np.array([-axis[1], axis[0], 0.0])
        slope = -normal[2] / scale
        # 取相邻三段的共同估计，不要求任一射线上恰好采到内外两个点。
        along = diff @ tangent
        residual = diff @ axis - slope * diff[:, 2]
        cuts = np.digitize(along, [-radius / 4, radius / 4])
        support = [residual[cuts == i] for i in range(3)]
        if min(map(len, support)) < 3 or np.ptp(xyz[:, 2]) < 0.7 * radius:
            continue
        centers = np.array([np.median(v) for v in support])
        scatter = np.ptp(centers)
        if scatter > 3 * noise / scale:
            continue
        center += axis * np.median(centers)
        # 以相对两侧的中位间隔为近似，薄壁或单侧可见时标出不确定度。
        span = 2 * np.median(np.abs(residual - np.median(centers)))
        if span <= 0:
            continue
        # 局部投影到上边界。若壁段向上仍延续，保留更靠近边界的邻域。
        near = points[obj.tree.query_ball_point(center, 2.6 * radius)] - center
        band = (np.abs(near @ tangent) < radius) & (
            np.abs(near @ axis - slope * near[:, 2]) <= span / 2 + 2.5 * noise / scale
        )
        heights = near[band, 2]
        if len(heights) < 10:
            continue
        depth = np.quantile(heights, 0.96)
        if depth < 0.2 * radius or depth * np.hypot(1, slope) > 2.1 * radius:
            continue
        confidence = (1 - vals[0] / vals[1]) / (1 + scatter / (2 * noise / scale))
        patches.append(
            dict(
                center=center,
                axis=axis,
                tangent=tangent,
                span=float(span),
                slope=float(slope),
                top_z=float(center[2] + depth),
                uncertainty=float(noise / scale),
                confidence=float(confidence),
            )
        )
    if not patches:
        return []

    # 壁面内外都要有开放空间；实体侧面的另一侧是材料，不能作为局部壁。
    mid = np.stack([r["center"] for r in patches])
    axis = np.stack([r["axis"] for r in patches])
    tangent = np.stack([r["tangent"] for r in patches])
    half = np.array([r["span"] for r in patches]) / 2
    depth = np.array([r["top_z"] for r in patches]) - mid[:, 2]
    shift = depth * np.array([r["slope"] for r in patches])
    probes = []
    for sign in (-1, 1):
        distance = half + 5 * noise + np.maximum(0, sign * shift)
        p = mid + (sign * distance)[:, None] * axis
        for t in (-0.35, 0, 0.35):
            probes.append(p + t * radius * tangent)
    probes = np.stack(probes, axis=1)
    free = (
        np.minimum(obj.sdf(probes.reshape(-1, 3)), obj.env.gap(probes.reshape(-1, 3)))
        .reshape(len(mid), -1)
        .min(axis=1)
        > noise
    )

    selected = []
    for i in sorted(np.flatnonzero(free), key=lambda i: -patches[i]["confidence"]):
        if any(
            np.linalg.norm(mid[i] - q["center"]) < radius and abs(axis[i] @ q["axis"]) > 0.92
            for q in selected
        ):
            continue
        selected.append(patches[i])
        if len(selected) == 32:
            break
    return selected
