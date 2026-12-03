from zipfile import ZipFile
from xml.etree import ElementTree as E
import re, posixpath
N={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def read(path, allowed_sheets):
 out={}
 with ZipFile(path) as z:
  names=set(z.namelist())
  if any(any(term in name.lower() for term in ('externallink','connections.xml','vbaproject','embeddings/')) for name in names):
   raise ValueError('Workbook contains external links, connections, macros or embedded objects.')
  for name in names:
   if name.endswith('.rels'):
    for rel in E.fromstring(z.read(name)):
     if rel.attrib.get('TargetMode','').lower()=='external':
      raise ValueError('External workbook relationships are not permitted.')
  strings=[]
  if 'xl/sharedStrings.xml' in z.namelist(): strings=[''.join(x.itertext()) for x in E.fromstring(z.read('xl/sharedStrings.xml'))]
  rel={r.attrib['Id']:r.attrib['Target'] for r in E.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
  for s in E.fromstring(z.read('xl/workbook.xml')).findall('m:sheets/m:sheet',N):
   if s.attrib['name'] not in allowed_sheets: continue
   target=rel[s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]; target=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
   if not target.startswith('xl/worksheets/') or target not in names: raise ValueError('Invalid worksheet relationship.')
   root=E.fromstring(z.read(target))
   if root.findall('.//m:f',N): raise ValueError('Only static published table values are accepted.')
   rows=[]
   for row in root.findall('m:sheetData/m:row',N):
    vals=[]
    for c in row:
     col=0
     for a in re.match('[A-Z]+',c.attrib['r']).group(): col=col*26+ord(a)-64
     vals.extend([None]*(col-len(vals)));v=c.find('m:v',N);t=c.attrib.get('t');v=v.text if v is not None else None
     if t=='inlineStr': v=''.join(c.find('m:is',N).itertext())
     elif t=='s':v=strings[int(v)]
     elif v is not None and t not in ['str','e','b']:
      try:v=float(v);v=int(v) if v.is_integer() else v
      except: pass
     vals[col-1]=v
    rows.append(vals)
   out[s.attrib['name']]=rows
 return out
