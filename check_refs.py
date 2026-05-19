import re, os

files = ['main.tex']
files += ['tables/' + f for f in os.listdir('tables') if f.endswith('.tex')]
ext_dir = '../results/figs_paper'
if os.path.isdir(ext_dir):
    files += [ext_dir + '/' + f for f in os.listdir(ext_dir) if f.endswith('.tex')]

text = ''
for fp in files:
    if os.path.isfile(fp):
        with open(fp, 'r', encoding='utf-8') as f:
            text += f.read() + '\n'

labels = set(re.findall(r'\\label\{(fig:[^}]+|tab:[^}]+)\}', text))
refs = set(re.findall(r'\\(?:ref|Ref|Cref|cref|autoref)\{(fig:[^}]+|tab:[^}]+)\}', text))

print(f'Labels found: {len(labels)}')
print(f'Refs found: {len(refs)}')
print()
print('--- Orphan labels (label without ref) ---')
for l in sorted(labels - refs):
    print(f'  {l}')
print()
print('--- Orphan refs (ref without label) ---')
for r in sorted(refs - labels):
    print(f'  {r}')
print()
print('--- Count refs per label ---')
for l in sorted(labels):
    pat = r'\\(?:ref|Ref|Cref|cref|autoref)\{' + re.escape(l) + r'\}'
    n = len(re.findall(pat, text))
    star = '*** ' if n == 0 else '    '
    print(f'{star}{l:<40} : {n}')
