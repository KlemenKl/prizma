import os
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

CLANKI_FILE = Path("clanki.json")

# Nastavi svoje iskalne poizvedbe za PubMed
PUBMED_POIZVEDBE = [
    "protein biomarker neurodegeneration[Title/Abstract]",
    "machine learning genomics clinical[Title/Abstract]",
]
MAX_CLANKOV_NA_POIZVEDBO = 2

# 1. Struktura odgovora za Gemini
class PovzetekClanka(BaseModel):
    naslov_slo: str = Field(description="Informativen, natančen in nesenzacionalističen slovenski naslov (max 12 besed).")
    kategorija: str = Field(description="Ena od: Medicina | Biologija in biokemija | Kemija | Fizika | Tehnologija in AI | Okolje | Psihologija | Drugo")
    tip_studije: str = Field(description="Tip študije in velikost vzorca, če je navedena.")
    tldr_javnost: str = Field(description="Kratek povzetek v 2 do 3 preprostih stavkih za širšo javnost.")
    podroben_povzetek: str = Field(description="Daljši, tekoč povzetek v dveh odstavkih (ločenih z \n\n). Prvi odstavek opiše ozadje, metode in glavne ugotovitve; drugi odstavek naravno vključi glavne omejitve študije in pojasni, zakaj rezultati še niso končni.")
    kljucne_besede: list[str] = Field(description="4 ključne besede v slovenščini.")

SISTEMSKI_PROMPT = """
VLOGA:
Deluješ kot strog, objektiven in kritičen znanstveni komunikator ter urednik slovenskega portala Prizma.
Preberi izvirni angleški povzetek in pripravi točen, razumljiv in nesenzacionalističen povzetek v brezhibni slovenščini.

STROGA PRAVILA:
1. Brez pretiravanja: Ne uporabljaj izrazov, kot so "revolucionarno", "prelomno", "končno zdravilo", "dokončno dokazano".
2. Ohrani znanstveno negotovost: Dosledno ločuj med korelacijo in vzročnostjo ("suggests" -> "nakazuje", "associated with" -> "povezano z").
3. Strogo se drži besedila: Ne dodajaj lastnih domnev. Če podatek (npr. velikost vzorca) ni naveden, to jasno omeni.
4. Enoten povzetek: Polje `podroben_povzetek` napiši kot tekoče, berljivo besedilo v dveh odstavkih brez podnaslovov ali alinej. V prvem odstavku predstavi raziskavo, metode in glavne številčne rezultate; v drugem odstavku naravno vključi glavne omejitve študije in kaj bi bilo še potrebno za potrditev rezultatov v praksi.
5. Slovenska terminologija: Uporabljaj uveljavljene slovenske izraze; če izraz ni uveljavljen, v oklepaju dodaj angleški original.
"""

def pridobi_nove_pubmed_clanke(poizvedba: str, retmax: int = 2) -> list[dict]:
    """Pridobi najnovejše članke s povzetkom in DOI prek brezplačnega PubMed API-ja."""
    q = urllib.parse.quote(poizvedba)
    search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={q}&retmax={retmax}&sort=date&retmode=json"
    with urllib.request.urlopen(search_url, timeout=20) as resp:
        ids = json.loads(resp.read().decode("utf-8"))["esearchresult"].get("idlist", [])
    if not ids:
        return []

    fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={','.join(ids)}&retmode=xml"
    with urllib.request.urlopen(fetch_url, timeout=20) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    rezultati = []
    for article in root.findall(".//PubmedArticle"):
        title_el = article.find(".//ArticleTitle")
        abstract_els = article.findall(".//AbstractText")
        doi_el = article.find(".//ArticleId[@IdType='doi']")

        naslov = "".join(title_el.itertext()).strip() if title_el is not None else ""
        povzetek = " ".join("".join(el.itertext()).strip() for el in abstract_els)
        doi = doi_el.text.strip() if doi_el is not None and doi_el.text else ""

        if naslov and povzetek and doi:
            rezultati.append({"naslov": naslov, "povzetek": povzetek, "doi": doi})
    return rezultati

def nalozi_clanke() -> list[dict]:
    if CLANKI_FILE.exists():
        return json.loads(CLANKI_FILE.read_text(encoding="utf-8"))
    return []

def shrani_clanke(clanki: list[dict]):
    CLANKI_FILE.write_text(json.dumps(clanki, ensure_ascii=False, indent=2), encoding="utf-8")

import time
from google.genai import errors

MODELI = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

def povzemi_s_gemini(client: genai.Client, clanek: dict) -> dict:
    vhod = f"NASLOV: {clanek['naslov']}\nDOI: {clanek['doi']}\nPOVZETEK:\n{clanek['povzetek']}"
    zadnja_napaka = None

    for model_name in MODELI:
        for poskus in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=vhod,
                    config=types.GenerateContentConfig(
                        system_instruction=SISTEMSKI_PROMPT,
                        response_mime_type="application/json",
                        response_schema=PovzetekClanka,
                        temperature=0.2,
                    ),
                )
                podatki = json.loads(response.text)
                podatki["datum"] = datetime.now().strftime("%Y-%m-%d")
                podatki["doi"] = clanek["doi"]
                podatki["objavljeno"] = False
                return podatki
            except errors.APIError as e:
                zadnja_napaka = e
                if e.code in (429, 500, 503, 504):
                    time.sleep(2 ** (poskus + 1))
                    continue
                raise

    raise zadnja_napaka

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Manjka okoljska spremenljivka GEMINI_API_KEY!")

    client = genai.Client(api_key=api_key)
    vsi_clanki = nalozi_clanke()
    obstojece_doi = {c.get("doi") for c in vsi_clanki}
    novi_stevec = 0

    for poizvedba in PUBMED_POIZVEDBE:
        for clanek in pridobi_nove_pubmed_clanke(poizvedba, retmax=MAX_CLANKOV_NA_POIZVEDBO):
            if clanek["doi"] in obstojece_doi:
                continue
            print(f"Povzemam: {clanek['doi']} ...")
            try:
                novi_zapis = povzemi_s_gemini(client, clanek)
            except Exception as e:
                print(f"Preskakujem {clanek['doi']} zaradi napake: {e}")
                continue
            vsi_clanki.insert(0, novi_zapis)
            obstojece_doi.add(clanek["doi"])
            novi_stevec += 1

    if novi_stevec > 0:
        shrani_clanke(vsi_clanki)
        print(f"Dodanih {novi_stevec} novih povzetkov v {CLANKI_FILE}.")
    else:
        print("Ni novih člankov.")

if __name__ == "__main__":
    main()
