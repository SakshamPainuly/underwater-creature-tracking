"""Build CATALOGUE.md from catalogue.json (links only; no PDFs are stored in this folder)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
papers = json.loads((root / 'catalogue.json').read_text())
full = sum(p['review'].startswith(('Full text', 'Key sections', 'Focused read', 'Detailed audit')) for p in papers)
out = [
    '# Paper-by-paper evidence catalogue',
    '',
    f'Research date: 25 October 2026. {len(papers)} sources; {full} read in full, in key sections, or audited in the September folder. '
    'The rest are assessed from abstracts or search excerpts, as each entry states.',
    '',
    'Relevance is a project-specific judgment, not a published ranking. "Full text" means methods and results were read; '
    '"key sections" means methods, augmentation and results sections; "abstract" or "search excerpt" means the full text '
    'was not read, usually because it was blocked. No method here was reproduced locally. Key numbers are copied from the '
    'source as read and belong to that paper\'s dataset, not ours.',
    '',
    '| # | Source | Group | Family | Review depth | Relevance |',
    '|---|---|---|---|---|---|',
]
for i, p in enumerate(papers, 1):
    out.append(f"| {i} | [{p['title']}]({p['url']}) ({p['year']}) | {p['group']} | {p['family']} | {p['review']} | {p['priority']} |")
out.extend(['', '## Individual assessments', ''])
for i, p in enumerate(papers, 1):
    out.extend([f"### {i}. {p['title']}", '',
                f"{p['authors']} — {p['year']}. **{p['priority']}.** {p['review']}.", '',
                f"**Key numbers:** {p['key_numbers']}", '', p['audit'], '', f"[Reading source]({p['url']}).", ''])
(root / 'CATALOGUE.md').write_text('\n'.join(out))
print(len(papers), 'sources;', full, 'read in depth')
