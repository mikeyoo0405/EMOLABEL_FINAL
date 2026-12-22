"""Cheap startup readiness check. Never loads models or modifies a database."""
import hashlib
import json
from pathlib import Path
import sys

from emolabel2.paths import resolve_inside_project


def auto_ready(root):
    try:
        marker_path=resolve_inside_project(root,'data/private/ser-ready.json',require_file=True)
        marker=json.loads(marker_path.read_text(encoding='utf-8'))
        report_dir=resolve_inside_project(root,marker['report'],must_exist=True)
        reports=resolve_inside_project(root,'data/reports',must_exist=True)
        if not report_dir.is_relative_to(reports):
            return False
        result_path=resolve_inside_project(root,report_dir/'result.json',require_file=True)
        result=json.loads(result_path.read_text(encoding='utf-8'))
        if result.get('status')!='completed' or result.get('model_fingerprint')!=marker['model_fingerprint']:
            return False
        manifest_path=resolve_inside_project(root,'models/ser/SenseVoiceSmall/emolabel-provenance.json',require_file=True)
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        if fingerprint!=marker['model_fingerprint']:
            return False
        env=resolve_inside_project(root,'.venv-ser',must_exist=True)
        if not (env/'bin/python').is_file():
            return False
        # A more recent interrupted/failed install must not inherit old success.
        for directory in reports.glob('ser-setup-*'):
            for name in ('started.json','result.json'):
                path=resolve_inside_project(root,directory/name)
                if path.is_file():
                    attempt=json.loads(path.read_text(encoding='utf-8'))
                    if attempt.get('started_at','') > marker['validated_at']:
                        return False
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


if __name__=='__main__':
    raise SystemExit(0 if auto_ready(Path(sys.argv[1])) else 1)
