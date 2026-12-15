"""Localized content-preserving revision of the supplied 60-reference PDF.
The exact 60-reference LaTeX source was not supplied. Untouched pages stay identical.
"""
from pathlib import Path
import fitz,re,json
from reportlab.pdfgen import canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_LEFT,TA_CENTER
P=Path(__file__).resolve().parent
SRC=P.parent/'CMAME_60_References_Wording_Corrected.pdf';OUT=P.parent/'CMAME_Final_Sole_Author_Verified.pdf'
base=fitz.open(SRC);d=fitz.open(SRC)
# Use a clean text block generated with embedded/vector type; not cover-up annotations.
def wipe(page,rect):
 page.add_redact_annot(fitz.Rect(rect),fill=(1,1,1),cross_out=False);page.apply_redactions(images=2,graphics=2,text=0)
def block(page,rect,html,size=10.5,leading=12.6,align=TA_LEFT):
 r=fitz.Rect(rect);fname=P/'_block.pdf';c=canvas.Canvas(str(fname),pagesize=(r.width,r.height));s=ParagraphStyle('paper',fontName='Times-Roman',fontSize=size,leading=leading,alignment=align,spaceBefore=0,spaceAfter=0);p=Paragraph(html,s);w,h=p.wrap(r.width,r.height);assert h<=r.height+.1,(h,r.height,html);p.drawOn(c,0,r.height-h);c.save();tmp=fitz.open(fname);page.show_pdf_page(r,tmp,0);tmp.close()
def putfig(page,rect,file):
 f=fitz.open(P/file);page.show_pdf_page(fitz.Rect(rect),f,0,keep_proportion=True);f.close()
# author information: official UTEP department name as listed on department website.
p=d[0];wipe(p,(70,118,542,180));block(p,(72,122,540,180),'<b>Sakib Shahrear Avro</b><br/>Department of Aerospace and Mechanical Engineering, The University of Texas at El Paso,<br/>El Paso, TX 79968, USA<br/>Corresponding author: ssavro@miners.utep.edu',size=10.8,leading=13,align=TA_CENTER)
# algorithm is a formal numbered pseudocode, retaining Table 2 to preserve references.
p=d[11];wipe(p,(70,76,542,293));putfig(p,(72,79,540,294),'table2.pdf')
# replace full figure and caption, retain page number; use exact arrays for figure 3.
p=d[14];wipe(p,(65,65,547,711));putfig(p,(72,143,540,585),'figure3.pdf');block(p,(72,597,540,704),'Figure 3: Two-family triangular strain fields at the first global maximum prescribed displacement (tension step 3 and shear step 9 of 10). Left: linear hereditary; center: nonlinear generator; right: nonlinear minus linear. Top: axial strain; bottom: engineering shear strain. Each positive field pair shares its actual value range; signed differences have separate zero-centered scales. Constant-strain values are computed from nodal histories reconstructed from the original weak-equilibrium matrices (maximum coefficient mismatch 9.1 × 10<super>−17</super>); all archived lag columns agree. Original nodal histories were not archived. No smoothing or color-bin remapping is used.',size=9.4,leading=11.6)
# fig 9 based directly on archived U arrays; independently repeat original solver and compare.
p=d[23];wipe(p,(65,65,547,711));putfig(p,(72,139,540,570),'new_3D_strain_fields.pdf');block(p,(72,583,540,704),'Figure 9: Computed element-center strains in the 512-element hexahedral models at normalized time <i>t/T</i> = 10/12 (prescribed displacement 0.055). Top: (a) linear hereditary and (b) nonlinear-inclusion axial strain; (c) absolute axial-strain difference. Bottom: (d) linear hereditary and (e) nonlinear-inclusion engineering shear strain; (f) absolute shear-strain difference. Lower-half reference-geometry cutaways retain cells with centers below <i>z</i> = 1/2. Each positive field pair shares its actual value range; absolute differences use separate scales. The inclusion section is outlined. Independent reruns of all four benchmark generators reproduced archived nodal displacements, forces, observation matrices and element-center strains exactly in the verification environment. No smoothing is applied.',size=9.4,leading=11.6)
# data availability, no invented DOI
p=d[31];wipe(p,(70,626,542,698));block(p,(72,629,540,704),'The reproducibility package includes FE generators, physical-cap solvers, numerical arrays or regeneration scripts, certificates, experimental replay routines and verified figure-generation scripts. Original public experimental data are cited in Refs. [59, 60]. The archived code and derived data are prepared for public release through GitHub and Zenodo; a persistent DOI will be added after the release is deposited.',size=10.7,leading=13)
# keep existing references unchanged, move page 33 reference area lower to fit declarations.
p=d[32];wipe(p,(69,65,543,735));block(p,(72,68,540,166),'<b>Declarations</b><br/><b>Funding:</b> No specific funding was received for this research.<br/><b>Competing interests:</b> The author declares no competing interests.<br/><b>CRediT authorship contribution:</b> Sakib Shahrear Avro: Conceptualization, methodology, software, formal analysis, investigation, validation, visualization, writing – original draft, writing – review and editing.<br/><b>Declaration of generative AI assistance:</b> ChatGPT (OpenAI) was used to assist with the literature review, language and grammar, formatting, mathematical presentation and computational workflow preparation and checking. The author takes full responsibility for the accuracy, originality and integrity of the work.',size=9.5,leading=10.5)
# copy reference heading and entries from original page exactly at original scale, shifted down 30pt
p.show_pdf_page(fitz.Rect(70,168,551,730),base,32,clip=fitz.Rect(70,138,551,700),keep_proportion=True)
# link email
p=d[0];p.insert_link({'kind':fitz.LINK_URI,'from':fitz.Rect(200,159,412,175),'uri':'mailto:ssavro@miners.utep.edu'})
meta=d.metadata;meta.update({'author':'Sakib Shahrear Avro','title':'Certified discrimination of hereditary constitutive models by adaptive mechanical and spectral refinement','subject':'Corrected sole-author manuscript; 60 references; numerical field replay'});d.set_metadata(meta)
d.save(OUT,garbage=4,deflate=True);d.close()
# compare all pages visually, reference integrity checked separately
out=fitz.open(OUT);changed=[]
for i,(a,b) in enumerate(zip(base,out)):
 if a.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False).samples!=b.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False).samples:changed.append(i+1)
assert len(out)==len(base)==36
print('Changed pages:',changed);assert set(changed)=={1,12,15,24,32,33},changed
for i in changed:out[i-1].get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(P/f'after-{i}.png')
# check that all 60 reference entries remain textually intact (from page 33 heading onwards)
def refs(doc):
 t=' '.join(doc[i].get_text() for i in range(32,36));t=t[t.index('References'):];t=re.sub(r'\n\s*(33|34|35|36)\s*\n',' ',t);parts=re.split(r'\[\s*(\d+)\s*\]',t);return {int(parts[i]):' '.join(parts[i+1].split()) for i in range(1,len(parts)-1,2)}
r0,r1=refs(base),refs(out);assert sorted(r0)==sorted(r1)==list(range(1,61));print('References retained:',len(r1));print('Potential text extraction differences:',[k for k in r0 if r0[k]!=r1[k]])
(P/'pdf_revision_audit.json').write_text(json.dumps({'pages':len(out),'changed_pages':changed,'unchanged_pages':36-len(changed),'reference_count':len(r1),'reference_text_extraction_differences':[k for k in r0 if r0[k]!=r1[k]]},indent=2))
