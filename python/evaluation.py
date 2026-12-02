"""Shared evaluation for HW4. No problem-solving logic; only model output parsing."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import pandas as pd

INT = r'[+-]?(?:[0-9]{1,3}(?:[ ][0-9]{3})+|[0-9]+)'
NUM = rf'(?:{INT}\s*/\s*{INT}|{INT}(?:[.,][0-9]+)?)'
UNIT = r'(?:грн\.?|коп\.?|км(?:²|³|\^2|\^3|2|3)?|дм(?:²|³|\^2|\^3|2|3)?|см(?:²|³|\^2|\^3|2|3)?|мм(?:²|³|\^2|\^3|2|3)?|м(?:²|³|\^2|\^3|2|3)?|кг|г|мг|т|ц|л|мл|год\.?|хв\.?|сек\.?|с|дн\.?|шт\.?|%|°)'
MARKER = re.compile(r'(?im)^\s*(?:#{1,6}\s*)?(?:\*{1,2}|__)?(?:остаточна\s+відповідь|відповідь|final\s+answer|answer)(?:\*{1,2}|__)?\s*:\s*(?:\*{1,2}|__)?[ \t]*')


def _clean(s):
    return str(s).replace('\u2212','-').replace('\u00a0',' ').replace('\u202f',' ').strip()


def normalize_answer(answer):
    """Normalize a single numeric value, preserving decimal vs fraction notation."""
    if answer is None: return None
    s = _clean(answer)
    if not re.fullmatch(NUM, s): return None
    s = re.sub(r'\s+', '', s).replace(',', '.')
    try:
        if '/' in s:
            a,b = map(int,s.split('/'))
            f = Fraction(a,b)
            return f'{f.numerator}/{f.denominator}'
        if '.' in s:
            d = Decimal(s)
            if not d: return '0'
            return format(d,'f').rstrip('0').rstrip('.')
        return str(int(s))
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None


def _candidate(line):
    s = _clean(line).strip('`*$ _')
    s = re.sub(r'^\\\((.*?)\\\)$',r'\1',s).strip()
    s = re.sub(r'^\\\[(.*?)\\\]$',r'\1',s).strip()
    s = re.sub(r'\\boxed\{(.*)\}',r'\1',s).strip()
    s = re.sub(r'\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{([+-]?\d+)\}',r'\1/\2',s)
    s = s.strip('`*$ _')
    m = re.fullmatch(rf'({NUM})(?:\s*{UNIT})?\s*\.?',s,flags=re.IGNORECASE)
    if not m: return None
    raw = m.group(1)
    return raw if normalize_answer(raw) is not None else None


def extract_answer(response):
    """Prefer the last explicit answer marker, then a standalone final line."""
    if response is None or pd.isna(response): return None
    s = str(response).strip()
    if not s: return None
    markers=list(MARKER.finditer(s))
    if markers:
        tail=s[markers[-1].end():].splitlines()
        return _candidate(tail[0]) if tail else None
    lines=[line for line in s.splitlines() if line.strip()]
    return _candidate(lines[-1]) if lines else None


def numeric_equivalent(a,b):
    try: return Fraction(a)==Fraction(b)
    except (ValueError, TypeError, ZeroDivisionError): return False


def _align(reference,predictions):
    assert {'id','raw_response'}.issubset(predictions.columns), 'Expected id, raw_response'
    assert reference.id.is_unique and predictions.id.is_unique, 'Duplicate IDs'
    assert set(reference.id)==set(predictions.id), 'Prediction IDs must exactly match reference IDs'
    return reference.merge(predictions[['id','raw_response']],on='id',how='left',sort=False,validate='one_to_one')


def evaluate_predictions(validation,predictions,fallback='0'):
    """Return row-level predictions, aggregate metrics and per-skill metrics.
    Exact match uses the same fallback as final submission; failures remain visible.
    Reference answers are never used to choose prediction format.
    """
    assert {'id','skill','answer'}.issubset(validation.columns)
    fallback = normalize_answer(fallback)
    assert fallback is not None, 'Invalid fallback'
    rows = _align(validation[['id','skill','answer']],predictions)
    rows = rows.rename(columns={'answer':'ground_truth'})
    rows['target'] = rows.ground_truth.map(normalize_answer)
    if rows.target.isna().any():
        raise ValueError('Unrecognized reference formats: '+str(rows.loc[rows.target.isna(),'ground_truth'].unique()[:10]))
    rows['extracted_answer'] = rows.raw_response.map(extract_answer)
    rows['normalized_answer'] = rows.extracted_answer.map(normalize_answer)
    rows['extraction_failed'] = rows.normalized_answer.isna()
    rows['prediction'] = rows.normalized_answer.fillna(fallback)
    rows['is_correct'] = rows.prediction.eq(rows.target)
    rows['numeric_equivalent'] = [numeric_equivalent(a,b) for a,b in zip(rows.prediction,rows.target)]
    rows['format_mismatch'] = rows.numeric_equivalent & ~rows.is_correct
    by_skill = rows.groupby('skill').agg(n=('id','size'),correct=('is_correct','sum'),
        accuracy=('is_correct','mean'),numeric_accuracy=('numeric_equivalent','mean'),
        extraction_failure_rate=('extraction_failed','mean'),format_mismatches=('format_mismatch','sum'))
    by_skill['errors'] = by_skill.n-by_skill.correct
    by_skill = by_skill.sort_values(['errors','n'],ascending=False)
    metrics = {'n':len(rows),'correct':int(rows.is_correct.sum()),
        'accuracy':float(rows.is_correct.mean()),'numeric_equivalence_accuracy':float(rows.numeric_equivalent.mean()),
        'macro_skill_accuracy':float(by_skill.accuracy.mean()),'extraction_failure_rate':float(rows.extraction_failed.mean()),
        'format_mismatch_count':int(rows.format_mismatch.sum()),
        'fallback_correct_count':int((rows.extraction_failed & rows.is_correct).sum())}
    return rows, metrics, by_skill


def make_submission(sample_submission,predictions,fallback='0'):
    """Align generated responses with sample submission order; no dummy test run."""
    fallback = normalize_answer(fallback)
    assert fallback is not None
    rows = _align(sample_submission[['id']],predictions)
    parsed=rows.raw_response.map(extract_answer).map(normalize_answer)
    out=pd.DataFrame({'id':rows.id,'answer':parsed.fillna(fallback)})
    assert out.id.tolist()==sample_submission.id.tolist()
    assert out.answer.map(normalize_answer).eq(out.answer).all()
    return out
