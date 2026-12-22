"""Private administrator settings; never returned through the web API."""
import getpass
import json
import os
import argparse
import tempfile
from pathlib import Path

KEYS = ('EMOLABEL_AUTHORIZED_DOWNLOAD', 'EMOLABEL_RIGHTS_BASIS',
        'EMOLABEL_ALLOWED_USE', 'YOUTUBE_API_KEY')


def save_api_key(root: Path, key: str) -> None:
    """Explicit local administrator action; never log or return the secret."""
    root = root.resolve(strict=True)
    if not key.strip() or any(c.isspace() for c in key.strip()):
        raise ValueError('공백 없는 API 키를 입력하세요')
    path = root / 'data/private/web-settings.json'
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('설정 경로가 프로젝트 밖이거나 심볼릭 링크입니다')
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    values = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if not isinstance(values, dict) or any(k not in KEYS or not isinstance(v, str) for k,v in values.items()):
        raise ValueError('기존 설정 형식이 올바르지 않습니다. 파일을 보존했습니다')
    values['YOUTUBE_API_KEY'] = key.strip()
    if os.name == 'posix':
        path.parent.chmod(0o700)
    fd, name = tempfile.mkstemp(prefix='.settings-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(values, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_settings(root: Path) -> None:
    path = root / 'data/private/web-settings.json'
    # Only the isolated Windows preflight may borrow this user's local key.
    # A normal team checkout always uses its own settings.
    if (not path.exists() and not path.is_symlink()
            and root == Path.home() / 'emolabel-preflight-ac3adfde'
            and (root / '.preflight-source').is_file()):
        if os.environ.get('YOUTUBE_API_KEY'):
            return
        source = Path.home() / 'emolabel2/data/private/web-settings.json'
        if source.resolve() != source or not source.is_file():
            return
        try:
            settings = json.loads(source.read_text(encoding='utf-8'))
            key = settings.get('YOUTUBE_API_KEY') if isinstance(settings, dict) else None
        except (ValueError, OSError):
            return
        if isinstance(key, str) and key and not any(c.isspace() for c in key):
            os.environ['YOUTUBE_API_KEY'] = key
        return
    if not path.exists():
        return
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('관리자 설정 경로가 올바르지 않습니다')
    if os.name == 'posix':
        path.parent.chmod(0o700)
        path.chmod(0o600)
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(values, dict) or any(
            key not in KEYS or not isinstance(value, str) for key, value in values.items()
        ):
            raise ValueError()
    except (ValueError, OSError):
        raise ValueError('관리자 설정 파일을 확인하세요: data/private/web-settings.json') from None
    for key, value in values.items():
        if key == 'YOUTUBE_API_KEY':
            os.environ.setdefault(key, value)


def main():
    parser = argparse.ArgumentParser(description='YouTube API 키를 로컬 비공개 설정에 저장')
    parser.add_argument('--from-env', action='store_true', help='현재 YOUTUBE_API_KEY를 비공개 파일에 저장')
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root / 'src/emolabel2').is_dir():
        raise SystemExit('~/emolabel2에서 실행하세요')
    key = os.environ.get('YOUTUBE_API_KEY', '') if args.from_env else getpass.getpass('YouTube API 키 (입력 내용은 표시되지 않음): ')
    if not key.strip():
        raise SystemExit('키가 없어 설정을 변경하지 않았습니다')
    save_api_key(root, key)
    print('로컬 설정 저장 완료. 다음 채널 수집부터 적용됩니다.')


if __name__ == '__main__':
    main()
