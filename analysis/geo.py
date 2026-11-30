"""Taxi-zone polygons -> simplified GeoJSON (lon/lat). Optional: the dashboard works without it."""
import json
import zipfile
from pathlib import Path

URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"


def build_geojson(root):
    out = Path(root) / "data/reference/taxi_zones.geojson"
    if out.exists():
        return json.loads(out.read_text())
    try:
        import requests, shapefile, pyproj
        from shapely.geometry import shape, mapping
        from shapely.ops import transform
        tmp = Path(root) / "data/raw"; tmp.mkdir(parents=True, exist_ok=True)
        zp = tmp / "taxi_zones.zip"
        if not zp.exists():
            r = requests.get(URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"}); r.raise_for_status()
            zp.write_bytes(r.content)
        d = tmp / "taxi_zones"; zipfile.ZipFile(zp).extractall(d)
        rd = shapefile.Reader(str(next(d.rglob("*.shp"))))
        fields = [f[0] for f in rd.fields[1:]]
        tf = pyproj.Transformer.from_crs(2263, 4326, always_xy=True).transform     # NY State Plane ft -> lon/lat
        rnd = lambda c: [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(float(x), 5) for x in c]
        feats = []
        for sr in rd.iterShapeRecords():
            rec = dict(zip(fields, sr.record))
            g = transform(tf, shape(sr.shape.__geo_interface__).simplify(120, preserve_topology=True))
            m = mapping(g); m["coordinates"] = rnd(m["coordinates"])
            feats.append({"type": "Feature", "id": int(rec["LocationID"]), "properties": {}, "geometry": m})
        gj = {"type": "FeatureCollection", "features": feats}
        out.write_text(json.dumps(gj))
        return gj
    except Exception as e:
        print(f"(zone map skipped: {e})")
        return None
