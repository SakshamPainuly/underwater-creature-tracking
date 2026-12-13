import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule

D = json.load(open('/mnt/user-data/outputs/decisions.json'))['decisions']
F = 'Arial'
H = Font(name=F, bold=True, color='FFFFFF'); HF = PatternFill('solid', fgColor='1F4E5A')
B = Font(name=F); BB = Font(name=F, bold=True); T = Font(name=F, bold=True, size=14)
N = Font(name=F, italic=True, color='595959', size=9)
thin = Side(style='thin', color='D0D7D9'); BOX = Border(top=thin, bottom=thin, left=thin, right=thin)
COL = {'present':'F8CBAD','missing':'F8CBAD','unsure':'FFE699','box':'D9C3F0','none':'C6E0B4','ok':'C6E0B4'}

def header(ws, row, names):
    for i, n in enumerate(names, 1):
        c = ws.cell(row, i, n); c.font = H; c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical='center'); c.border = BOX

def body(ws):
    for r in ws.iter_rows():
        for c in r:
            if c.font is None or c.font.name != F: c.font = Font(name=F, bold=c.font.bold if c.font else False, italic=c.font.italic if c.font else False, color=c.font.color if c.font else None, size=c.font.size if c.font else 11)

wb = Workbook()
# ---------------- Frames
fr = wb.active; fr.title = 'Frames'
cols = ['Frame ID','Set','Split','Deployment','Verdict','Confidence','Marked lobsters','Note','Your verdict','Your note']
header(fr, 1, cols)
order = sorted(D, key=lambda d: (d['kind'] != 'negative', d['split'] != 'test', d['group'], d['id']))
for i, d in enumerate(order, 2):
    vals = [d['id'], 'Assumed negative' if d['kind']=='negative' else 'Labelled sample', d['split'], d['group'],
            d['verdict'], d['confidence'], len(d['points']), d['note'], None, None]
    for j, v in enumerate(vals, 1):
        c = fr.cell(i, j, v); c.font = B; c.border = BOX
        if j == 8: c.alignment = Alignment(wrap_text=True, vertical='top')
    fr.cell(i, 5).fill = PatternFill('solid', fgColor=COL[d['verdict']])
    for j in (9, 10): fr.cell(i, j).fill = PatternFill('solid', fgColor='FFFF00')
last = len(order) + 1
for j, w in enumerate([44, 17, 8, 26, 11, 12, 10, 70, 14, 30], 1): fr.column_dimensions[get_column_letter(j)].width = w
fr.freeze_panes = 'B2'; fr.auto_filter.ref = f'A1:J{last}'
dv = DataValidation(type='list', formula1='"none,present,unsure,bad,ok,missing,box"', allow_blank=True)
fr.add_data_validation(dv); dv.add(f'I2:I{last}')
# effective verdict column (your verdict overrides Claude's)
fr.cell(1, 11, 'Final verdict').font = H; fr.cell(1, 11).fill = HF; fr.cell(1, 11).border = BOX
for i in range(2, last + 1):
    c = fr.cell(i, 11, f'=IF(I{i}<>"",I{i},E{i})'); c.font = B; c.border = BOX
fr.column_dimensions['K'].width = 13; fr.auto_filter.ref = f'A1:K{last}'
fr.cell(last + 2, 1, 'Edit only the yellow columns (Your verdict, Your note). Final verdict uses your verdict when present, otherwise Claude\'s. Verdicts for assumed negatives: none / present / unsure / bad; for labelled samples: ok / missing / box / unsure.').font = N
fr.cell(last + 3, 1, 'Source: Claude visual review of 1440-px contrast-boosted review copies, 15 Oct 2026 (artifacts/annotation_audit_v1/decisions.json). "Marked lobsters" = approximate centre points, not boxes.').font = N

R = f"Frames!$K$2:$K${last}"; S = f"Frames!$B$2:$B${last}"; SP = f"Frames!$C$2:$C${last}"; G = f"Frames!$D$2:$D${last}"; CF = f"Frames!$F$2:$F${last}"
# ---------------- Summary
sm = wb.create_sheet('Summary', 0)
sm['A1'] = 'Lobster Label Audit — Results'; sm['A1'].font = T
sm['A2'] = 'Annotation audit v1 · 331 frames · reviewer: Claude (visual review, not a domain expert) · counts update from the Frames sheet'; sm['A2'].font = N
r = 4
sm.cell(r, 1, 'Assumed negatives (241 Set 2000 frames with no label file)').font = BB; r += 1
header(sm, r, ['Verdict', 'Frames', 'Share', 'Meaning']); r += 1
neg_start = r
for v, m in [('present','Lobster visible — wrongly treated as empty'),('unsure','Possible lobster; cannot confirm'),('none','No lobster seen — keep as negative'),('bad','Unusable frame')]:
    sm.cell(r,1,v); sm.cell(r,2,f'=COUNTIFS({S},"Assumed negative",{R},"{v}")'); sm.cell(r,3,f'=IF(SUM($B${neg_start}:$B${neg_start+3})=0,0,B{r}/SUM($B${neg_start}:$B${neg_start+3}))'); sm.cell(r,4,m); r += 1
sm.cell(r,1,'Total').font = BB; sm.cell(r,2,f'=SUM(B{neg_start}:B{r-1})').font = BB; r += 1
sm.cell(r,1,'  of which "present" at high confidence'); sm.cell(r,2,f'=COUNTIFS({S},"Assumed negative",{R},"present",{CF},"high")'); r += 1
sm.cell(r,1,'  test-split "negatives" containing lobsters'); sm.cell(r,2,f'=COUNTIFS({S},"Assumed negative",{SP},"test",{R},"present")'); r += 1
sm.cell(r,1,'  test-split "negatives" total'); sm.cell(r,2,f'=COUNTIFS({S},"Assumed negative",{SP},"test")'); r += 2

sm.cell(r, 1, 'Labelled sample (2 frames per deployment, 90 frames)').font = BB; r += 1
header(sm, r, ['Verdict', 'Frames', 'Share', 'Meaning']); r += 1
pos_start = r
for v, m in [('missing','Lobsters visible with no box'),('box','A box is wrong (e.g. on the camera rig)'),('unsure','Could not judge (mostly red-lit)'),('ok','Labels look complete')]:
    sm.cell(r,1,v); sm.cell(r,2,f'=COUNTIFS({S},"Labelled sample",{R},"{v}")'); sm.cell(r,3,f'=IF(SUM($B${pos_start}:$B${pos_start+3})=0,0,B{r}/SUM($B${pos_start}:$B${pos_start+3}))'); sm.cell(r,4,m); r += 1
sm.cell(r,1,'Total').font = BB; sm.cell(r,2,f'=SUM(B{pos_start}:B{r-1})').font = BB; r += 1
sm.cell(r,1,'  unboxed lobsters marked in labelled frames'); sm.cell(r,2,f'=SUMIFS(Frames!$G$2:$G${last},{S},"Labelled sample",{R},"missing")'); r += 2

sm.cell(r,1,'What this means').font = BB; r += 1
for t in ['The current labels teach the model to ignore real lobsters and count correct detections as false positives.',
          'Any mAP figure, including raw-vs-enhanced comparisons, is measured against wrong answers until labels are fixed.',
          'The test split currently has no genuine empty frames, so false positives on empty frames cannot be measured there.',
          'Errors cluster by deployment, suggesting label files were lost rather than frames being empty.']:
    sm.cell(r,1,'• ' + t); r += 1
r += 1
sm.cell(r,1,'Confidence in these verdicts').font = BB; r += 1
for t in ['High: the obvious cases — clear lobsters at the bait, and most missing boxes in labelled frames.',
          'Lower: dark, partly hidden shapes under the bait bag (06_HERR_02) and red-lit 13_CHOR_03 frames.',
          'Reviewed at reduced resolution with contrast boosted; the 5-epoch model\'s detections were used only as hints.']:
    sm.cell(r,1,'• ' + t); r += 1
for row in sm.iter_rows():
    for c in row:
        if c.value is not None and c.font.name != F: c.font = Font(name=F, bold=c.font.bold)
for rr in range(neg_start, neg_start+4): sm.cell(rr,3).number_format = '0.0%'
for rr in range(pos_start, pos_start+4): sm.cell(rr,3).number_format = '0.0%'
for j, w in enumerate([46, 10, 9, 48], 1): sm.column_dimensions[get_column_letter(j)].width = w

# ---------------- By Deployment
bd = wb.create_sheet('By Deployment', 1)
bd['A1'] = 'Assumed negatives by deployment'; bd['A1'].font = T
bd['A2'] = 'Sorted by frames with lobsters (at time of review). Counts recalculate from the Frames sheet.'; bd['A2'].font = N
header(bd, 4, ['Deployment','Split','Assumed negatives','Lobster present','Unsure','No lobster','% with lobster','Labelled sample: frames missing boxes'])
groups = {}
for d in D:
    if d['kind']=='negative':
        g = groups.setdefault(d['group'], [d['split'],0]); g[1] += d['verdict']=='present'
gl = sorted(groups.items(), key=lambda x: (-x[1][1], x[0]))
for i,(g,(sp,_)) in enumerate(gl, 5):
    bd.cell(i,1,g); bd.cell(i,2,sp)
    bd.cell(i,3,f'=COUNTIFS({G},A{i},{S},"Assumed negative")')
    bd.cell(i,4,f'=COUNTIFS({G},A{i},{S},"Assumed negative",{R},"present")')
    bd.cell(i,5,f'=COUNTIFS({G},A{i},{S},"Assumed negative",{R},"unsure")')
    bd.cell(i,6,f'=COUNTIFS({G},A{i},{S},"Assumed negative",{R},"none")')
    bd.cell(i,7,f'=IF(C{i}=0,0,D{i}/C{i})'); bd.cell(i,7).number_format = '0%'
    bd.cell(i,8,f'=COUNTIFS({G},A{i},{S},"Labelled sample",{R},"missing")')
    for j in range(1,9): bd.cell(i,j).font = B; bd.cell(i,j).border = BOX
end = 4 + len(gl)
bd.cell(end+1,1,'Total').font = BB
for j,col in zip(range(3,7),'CDEF'): bd.cell(end+1,j,f'=SUM({col}5:{col}{end})').font = BB
bd.conditional_formatting.add(f'G5:G{end}', FormulaRule(formula=[f'G5>=0.5'], fill=PatternFill('solid', fgColor='F8CBAD')))
for j,w in enumerate([28,8,12,12,9,11,12,18],1): bd.column_dimensions[get_column_letter(j)].width = w
bd.freeze_panes = 'A5'

# ---------------- Next Steps
ns = wb.create_sheet('Next Steps', 2)
ns['A1'] = 'Proposed next steps'; ns['A1'].font = T
header(ns, 3, ['#','Step','Detail','Impact','Effort','Compute','Status'])
steps = [
 (1,'Check the original Set 2000 source for missing label files','Errors cluster by deployment (e.g. 06_HERR_12: 24 of 28). Recovering lost files is much faster than relabelling.','High','Low','None'),
 (2,'Build corrected dataset v2 (new folder; originals untouched)','Keep only the frames judged empty as negatives; exclude present/unsure frames from training and the FP metric until boxed.','High','Low','None'),
 (3,'Generate suggested boxes for missing lobsters','Model-assisted pre-labels exported for Label Studio or CVAT, so boxes are accepted or adjusted rather than drawn.','High','Medium','Low'),
 (4,'Box the missing lobsters (human review)','Marked points are approximate centres only; real boxes need a person.','High','Medium','None'),
 (5,'Rebuild the canonical split on v2 labels and re-verify','Restores a test set with genuine empty frames for the false-positive metric.','High','Low','None'),
 (6,'Run the raw baseline (3 seeds) on corrected labels','Sets the noise floor before any enhancement or augmentation comparison.','High','Low','~3 GPU runs'),
]
for i, s in enumerate(steps, 4):
    for j, v in enumerate(s, 1):
        c = ns.cell(i, j, v); c.font = B; c.border = BOX; c.alignment = Alignment(wrap_text=True, vertical='top')
    c = ns.cell(i, 7, 'Not started'); c.font = B; c.border = BOX; c.fill = PatternFill('solid', fgColor='FFFF00')
dv2 = DataValidation(type='list', formula1='"Not started,In progress,Done,Skipped"'); ns.add_data_validation(dv2); dv2.add('G4:G9')
ns.cell(11,1,'Edit the yellow Status column as steps progress.').font = N
for j,w in enumerate([4,44,60,9,9,12,13],1): ns.column_dimensions[get_column_letter(j)].width = w

wb.save('/mnt/user-data/outputs/Lobster_Label_Audit.xlsx')
