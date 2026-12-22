"""Audio-only backfill and paired human-gold evaluation; no downloads here."""
import argparse
import json
from pathlib import Path

from emolabel2.paths import resolve_inside_project
from emolabel2.storage import open_database, initialize_schema
from emolabel2.emotion.multimodal import evaluation
from emolabel2.emotion.ser import backfill


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('backfill','evaluate'))
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--database', default='data/emolabel2.sqlite3')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--batch-id')
    scope.add_argument('--candidate-id', action='append')
    scope.add_argument('--all', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--output', help='New JSON file inside project (never overwrite)')
    args = parser.parse_args()
    if args.action == 'evaluate' and (args.batch_id or args.candidate_id or args.all or args.retry_failed):
        parser.error('evaluate uses all current accepted gold labels; backfill selectors do not apply')
    root = args.project_root.resolve(strict=True)
    destination = resolve_inside_project(root,args.output) if args.output else None
    if destination and destination.exists():
        parser.error('output file already exists')
    connection = open_database(resolve_inside_project(root,args.database,must_exist=True,require_file=True))
    try:
        initialize_schema(connection)
        if args.action == 'evaluate':
            result = evaluation(connection)
        else:
            if not (args.batch_id or args.candidate_id or args.all):
                parser.error('select --batch-id, --candidate-id or --all explicitly')
            if args.candidate_id:
                ids = args.candidate_id
            elif args.batch_id:
                ids = [r[0] for r in connection.execute('''SELECT DISTINCT l.candidate_id
                    FROM candidate_run_links l JOIN batch_items b ON b.run_id=l.run_id
                    WHERE b.batch_id=? ORDER BY l.candidate_id''',(args.batch_id,))]
            else:
                ids = [r[0] for r in connection.execute('SELECT candidate_id FROM candidates ORDER BY candidate_id')]
            result = backfill(connection,root,ids,retry_failed=args.retry_failed,
                              progress=lambda value: print(json.dumps(value,ensure_ascii=False),flush=True))
        payload = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if destination:
            destination.parent.mkdir(parents=True,exist_ok=True)
            with destination.open('x',encoding='utf-8') as file:
                file.write(payload+'\n')
        else:
            print(payload)
    finally:
        connection.close()


if __name__ == '__main__':
    main()
