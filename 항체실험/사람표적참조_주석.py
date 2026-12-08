# -*- coding: utf-8 -*-
"""조건 2(사람 단백질 표적 MAGE)의 original 참조 만들기.

조건 1은 MAGE가 사전학습한 말뭉치(MAGE_annotated_training_data.zip, 18,507쌍)를
original 참조로 쓴다. 조건 2의 기반 모델은 그 말뭉치를 본 적이 없고
datasets/2안_사람단백질_18507쌍_MAGE_2번쨰_실험용.csv로 사전학습했다.
참조의 역할(기반 모델이 본 서열)을 그대로 두려면 파일을 바꿔야 한다.

LoRA.py의 annotate_sequences를 그대로 불러 쓰므로 번호 매김 설정은 분석과 같다.
결과 CSV는 zip 참조와 같은 열 이름(VH_AA, VL_AA, FWR1.H ... FWR4.L, id)을 갖는다.

실행:
  python 항체실험/사람표적참조_주석.py \
    --data datasets/2안_사람단백질_18507쌍_MAGE_2번쨰_실험용.csv \
    --cache 항체실험/생성결과/인간항체_생성비교_20261208_시드42/ANARCI_고유서열 \
    --output 항체실험/캐시/분석도구/사람표적참조_18507쌍_IMGT주석.csv
"""
import argparse, csv, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_lora_module():
    spec = importlib.util.spec_from_file_location('lora_analysis', HERE / 'LoRA.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['lora_analysis'] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/2안_사람단백질_18507쌍_MAGE_2번쨰_실험용.csv')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    lora = load_lora_module()
    with args.data.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    print(json.dumps(dict(phase='loaded', rows=len(rows))), flush=True)

    sequences = sorted({r[key] for r in rows for key in ('VH_AA', 'VL_AA') if r.get(key)})
    annotations = lora.annotate_sequences(sequences, args.cache)

    out_rows = []
    failures = {'H': 0, 'L': 0}
    for index, row in enumerate(rows, start=1):
        record = {
            'id': row.get('id') or f'original_{index:05d}',
            'VH_AA': row.get('VH_AA', ''),
            'VL_AA': row.get('VL_AA', ''),
            'antigen_name': row.get('antigen_name', ''),
            'uniprot': row.get('uniprot', ''),
            'source': row.get('source', ''),
        }
        for label, key in (('H', 'VH_AA'), ('L', 'VL_AA')):
            annotation = annotations.get(row.get(key, ''), {})
            if annotation.get('success'):
                for region, sequence in annotation['regions'].items():
                    record[f'{region}.{label}'] = sequence
                record[f'v_gene.{label}'] = annotation['v_gene'].split('*')[0]
                record[f'v_identity.{label}'] = annotation['v_identity']
            else:
                failures[label] += 1
                for region in lora.REGIONS:
                    record[f'{region}.{label}'] = ''
        out_rows.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lora.write_csv(args.output, out_rows)
    available = {
        field: sum(bool(r.get(field)) for r in out_rows)
        for field in ['VH_AA', 'VL_AA'] + [f'{region}.{chain}' for chain in ('H', 'L') for region in lora.REGIONS]
    }
    meta = dict(
        source_csv=str(args.data),
        source_csv_sha256=lora.sha256(args.data),
        rows=len(out_rows),
        unique_chains=len(sequences),
        annotation_failures=failures,
        available_counts=available,
        scheme='IMGT',
        allowed_species=['human'],
        packages={name: lora.analysis_package_version(name) for name in ('abnumber', 'anarci', 'hmmer')},
    )
    lora.write_json(args.output.with_suffix('.json'), meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
