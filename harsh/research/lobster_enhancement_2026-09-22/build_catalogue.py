"""Validate local research PDFs and build a linked reading catalogue."""
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader

root = Path(__file__).resolve().parent
papers = json.loads((root / 'catalogue.json').read_text())
for paper in papers:
    if paper['id'] == 'UIF2022':
        paper['authors'] = 'Zheng, Chen, Lin and Zhao'
    if paper['id'] == 'perceptual2020':
        paper['authors'] = 'Chen et al.'
manifest = []
for paper in papers:
    path = root / 'papers' / (paper['id'] + '.pdf')
    item = {'id': paper['id'], 'reading_url': paper['url'], 'checked_date': '2026-09-22'}
    if path.exists():
        try:
            reader = PdfReader(path)
            if len(reader.pages) < 1:
                raise ValueError('PDF has no pages')
            item.update(status='downloaded_valid_pdf', local_path=str(path),
                        pages=len(reader.pages), bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (root / 'extracted' / (paper['id'] + '.txt')).write_text(
                '\n'.join(page.extract_text() or '' for page in reader.pages))
        except Exception as exc:
            item.update(status='download_invalid', error=str(exc))
    else:
        item['status'] = 'online_reading_link_only'
    manifest.append(item)
(root / 'catalogue.json').write_text(json.dumps(papers, indent=2, ensure_ascii=False))
(root / 'download_manifest.json').write_text(json.dumps(manifest, indent=2))
count = sum(x['status'] == 'downloaded_valid_pdf' for x in manifest)
out = [
    '# Paper-by-paper evidence catalogue',
    '',
    f'Search cutoff: 22 September 2026. {len(papers)} papers; {count} validated local PDFs.',
    '',
    'Relevance is a project-specific judgment, not a published leaderboard. Detailed audit means methods/evaluation and decision-relevant limitations were inspected; focused read means selected sections; screened means an initial assessment from primary abstracts, project pages or accessible excerpts. None of these labels means the method was reproduced locally. Downloading a PDF does not upgrade its review depth.',
    '',
    'Free access can be an author manuscript or preprint rather than an openly licensed final version. Code licenses, pretrained weights and dataset terms are separate and were not exhaustively checked. Where no valid local copy is listed, use the online reading link. The fusion-2012 university link is a collection containing that paper.',
    '',
    '| # | Paper / free source | Family | Review depth | Relevance |',
    '|---|---|---|---|---|',
]
for i, paper in enumerate(papers, 1):
    out.append(f"| {i} | [{paper['title']}]({paper['url']}) ({paper['year']}) | {paper['family']} | {paper['review']} | {paper['priority']} |")
out.extend(['', '## Individual assessments', ''])
for i, (paper, item) in enumerate(zip(papers, manifest), 1):
    out.extend([f"### {i}. {paper['title']}", '',
                f"{paper['authors']} — {paper['year']}. **{paper['priority']}.** {paper['review']}.", '',
                paper['audit'], '', f"[Free reading source]({paper['url']})."])
    if item['status'] == 'downloaded_valid_pdf':
        out.append(f"[Local PDF](papers/{paper['id']}.pdf), {item['pages']} pages. SHA-256 recorded in the download manifest.")
    else:
        out.append('Local PDF unavailable; online source retained.')
    out.append('')
out.extend(['## Verified resource entry points', '',
            '- [Water-Net / UIEB author page](https://li-chongyi.github.io/proj_benchmark.html): dataset terms and TensorFlow/PyTorch links.',
            '- [FUnIE-GAN author laboratory](https://irvlab.cs.umn.edu/projects/funie-gan): paper, model/code and EUVP links.',
            '- [Haze-lines author project](https://berman-dana.github.io/UnderwaterColorRestoration/index.html): code and capture information.',
            '- [IBLA author repository](https://github.com/ytpeng-aimlab/Underwater-Image-Restoration-based-on-Image-Blurriness-and-Light-Absorption): MATLAB implementation.',
            '- [LOBSTgER repository](https://github.com/mentzelopoulos/Latent_UnderWater_Diffusion): inspect reuse terms and actual checkpoint availability; see report caveat.',
            '- [Survey authors’ resource collection](https://github.com/YuZhao1999/UIE): starting point for expanding coverage beyond this shortlist.',
            '', 'Paper-stated code links (not installed or runtime-verified):', '',
            '- [WWE-UIE](https://github.com/chingheng0808/WWE-UIE)',
            '- [UIE-UnFold](https://github.com/CXH-Research/UIE-UnFold)',
            '- [WF-Diff](https://github.com/zhihefang/WF-Diff)',
            '- [UVEB](https://github.com/yzbouc/UVEB)',
            '- [UnDIVE](https://github.com/suhas-srinath/undive)',
            '- [pi-SUB](https://github.com/airl-iisc/pi-SUB)', ''])
(root / 'CATALOGUE.md').write_text('\n'.join(out))
print(json.dumps({'catalogued_papers': len(papers), 'valid_local_pdfs': count,
                  'other_statuses': [x for x in manifest if x['status'] != 'downloaded_valid_pdf']}, indent=2))
