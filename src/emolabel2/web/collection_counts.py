"""Separate source-video counts from candidate-clip counts."""
def collection_counts(job, live_batch=None):
    result=job.get('result') or {}
    summary=job.get('summary') or {}
    downloads=result.get('downloads',{}).get('items',[])
    batch=result.get('batch',{}).get('items',[])
    requested=job.get('target_count')
    if requested is None:
        requested=result.get('unique_count')
    downloaded=job.get('downloaded_count',summary.get('downloaded_count'))
    if downloaded is None and result:
        downloaded=sum(item.get('status')=='completed' for item in downloads)
    live=live_batch or {}
    analyzed=live.get('analyzed',sum(item.get('status')=='completed' for item in batch))
    candidates=live.get('candidates',sum(int(item.get('candidate_count') or 0) for item in batch))
    terminal=job.get('status')=='completed'
    return dict(requested=requested,downloaded=downloaded,analyzed=analyzed,candidates=candidates,
                duplicates=summary.get('duplicate_count',job.get('download_duplicates')),
                download_failed=(sum(item.get('status')=='failed' for item in downloads)+len(result.get('invalid_inputs',[]))) if result else job.get('download_failed'),
                analysis_failed=live.get('analysis_failed',sum(item.get('status')=='failed' for item in batch)),
                target_shortfall=max(0,requested-downloaded) if terminal and requested is not None and downloaded is not None else None)
