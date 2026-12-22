"""Discovery preview writes only an ephemeral database, never starts downloads."""
from emolabel2.storage import open_database, initialize_schema
from emolabel2.youtube.channel import discover_channel_videos, normalize_channel_reference
from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file


def preview_channel(db, root, channel, key, target, *, discover=discover_channel_videos):
    normalize_channel_reference(channel)
    target=int(target)
    if not 1<=target<=100:
        raise ValueError('가져올 영상 개수는 1~100이어야 합니다')
    limit=min(500,max(100,target*10))
    temporary=open_database(':memory:')
    try:
        initialize_schema(temporary)
        found=discover(temporary,channel,key,max_videos=limit,short_max_seconds=180)
    finally:
        temporary.close()
    ids=list(dict.fromkeys(item['youtube_video_id'] for item in found.get('short_candidates',[])))
    downloaded=0; blocked=0; damaged=0
    for vid in ids:
        row=db.execute('SELECT * FROM youtube_sources WHERE youtube_video_id=?',(vid,)).fetchone()
        if row is None:
            continue
        if row['rights_status']=='blocked':
            blocked+=1
            continue
        if row['file_status'] in ('staged','linked'):
            try:
                path=resolve_inside_project(root,row['local_path'],must_exist=True,require_file=True)
                if sha256_file(path)!=row['file_hash']:
                    raise ValueError('hash mismatch')
                downloaded+=1
            except (OSError,ValueError):
                damaged+=1
    return dict(requested=target,search_limit=limit,examined=found.get('examined_count',len(found.get('items',[]))),
                has_more=found.get('has_more'),
                shorts_candidates=len(ids),downloaded_verified=downloaded,
                new_candidates=len(ids)-downloaded-blocked-damaged,blocked=blocked,
                local_file_needs_attention=damaged,metadata_failures=len(found.get('failures',[])),
                note='조회 범위 내 길이 기반 Shorts 후보입니다. 전체 채널·실제 다운로드 성공을 보장하지 않습니다.')
