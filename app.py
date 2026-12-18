import os
import pickle
from urllib.parse import urlparse

import numpy as np
import requests
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# ----------------------------------------------------------------------------
# Language strings (English / Hindi)
# ----------------------------------------------------------------------------
T = {
    "en": {
        "title": "📰 Fake News Detector",
        "intro": "Check news in 2 ways: enter an article link (URL), or verify something you heard.",
        "tab_text": "📝 Check Text",
        "tab_url": "🔗 Check URL",
        "tab_claim": "🗣️ Verify a Rumor",
        "headline": "Headline / Title",
        "article": "Article text",
        "article_ph": "Paste the full article here...",
        "check": "Check",
        "empty": "Please enter some text first.",
        "short": "The model was trained on articles of 30+ words, so results on short text may be less reliable.",
        "real": "✅ This news looks *REAL*",
        "fake": "🚨 This news looks *FAKE*",
        "conf": "Approx. confidence",
        "translated": "Text was translated to English before checking (the model is trained on English).",
        "tr_fail": "Translation failed, so the model could not check this text. Please try English text.",
        "model_note": "Note: the model guesses from writing style only. It does NOT verify facts. To check whether a claim is true, use the 'Verify a Rumor' tab.",
        "disclaimer": "This is an ML model's estimate based on writing style, not a fact check, and is not 100% accurate. Always verify important news with trusted sources.",
        "url_label": "News article link (URL)",
        "url_btn": "Check from link",
        "url_bad": "Please enter a valid URL (e.g. https://...).",
        "url_err": "Could not open the page: ",
        "url_notext": "Could not extract article text from this page (it may be behind a login or paywall).",
        "fetching": "Fetching the article...",
        "f_title": "Title",
        "preview": "Extracted text (preview)",
        "src_trusted": "🟢 This website ({}) is in our list of trusted news sources.",
        "src_fc": "🔎 This is a fact-checking website ({}).",
        "src_unknown": "🟡 This website ({}) is not in our trusted list. That does not mean it is fake, but judge the source yourself.",
        "claim_label": "Write what you heard",
        "claim_ph": "e.g. All banks across the country will be closed for 10 days from tomorrow",
        "claim_btn": "Verify",
        "searching": "Searching the web...",
        "search_err": "Search service is unavailable right now. Please try again later.",
        "v_trusted": "✅ This was covered by multiple trusted news sources. Still, read the articles below, as outlets may also report a claim to debunk it.",
        "v_limited": "🟡 Only 1 trusted source has related coverage. Be careful.",
        "v_none": "⚠️ No trusted news source covers this. Treat it as unverified and do not forward it.",
        "v_fc": "🔎 Fact-checkers have written about something similar. Please read the links below.",
        "trusted_hdr": "Results from trusted news sources",
        "fc_hdr": "Fact-checking articles",
        "google_hdr": "Google Fact Check results",
        "rating": "Rating",
        "claim_caveat": "This tool matches web search results against a list of trusted sources. It cannot give the final truth, so open and read the links yourself.",
        "no_results": "No results found.",
        "tech": "Technical details",
    },
    "hi": {
        "title": "📰 फेक न्यूज़ डिटेक्टर",
        "intro": "खबर 2 तरीकों से जाँचें: आर्टिकल का लिंक (URL) डालें, या कोई सुनी हुई बात वेरिफाई करें।",
        "tab_text": "📝 टेक्स्ट जाँचें",
        "tab_url": "🔗 URL से जाँचें",
        "tab_claim": "🗣️ सुनी हुई बात वेरिफाई करें",
        "headline": "हेडलाइन / शीर्षक",
        "article": "खबर का पूरा टेक्स्ट",
        "article_ph": "पूरी खबर यहाँ पेस्ट करें...",
        "check": "जाँचें",
        "empty": "पहले कुछ टेक्स्ट डालें।",
        "short": "मॉडल 30+ शब्दों वाले आर्टिकल पर ट्रेन हुआ है, इसलिए छोटे टेक्स्ट पर नतीजा कम भरोसेमंद हो सकता है।",
        "real": "✅ यह खबर *असली (REAL)* लग रही है",
        "fake": "🚨 यह खबर *फेक (FAKE)* लग रही है",
        "conf": "अनुमानित कॉन्फिडेंस",
        "translated": "टेक्स्ट को अंग्रेज़ी में अनुवाद करके जाँचा गया (मॉडल अंग्रेज़ी पर ट्रेन हुआ है)।",
        "tr_fail": "अनुवाद नहीं हो सका, इसलिए मॉडल से जाँच नहीं हो पाई। कृपया अंग्रेज़ी टेक्स्ट आज़माएँ।",
        "model_note": "ध्यान दें: मॉडल सिर्फ़ लिखने के अंदाज़ से अंदाज़ा लगाता है, तथ्य वेरिफाई नहीं करता। किसी बात की सच्चाई जाँचने के लिए 'सुनी हुई बात वेरिफाई करें' टैब इस्तेमाल करें।",
        "disclaimer": "यह ML मॉडल का अंदाज़ा है जो लिखने के अंदाज़ पर आधारित है, तथ्यों की जाँच नहीं। यह 100% सही नहीं होता। ज़रूरी खबरों को हमेशा भरोसेमंद स्रोतों से जाँचें।",
        "url_label": "न्यूज़ आर्टिकल का लिंक (URL)",
        "url_btn": "लिंक से जाँचें",
        "url_bad": "कृपया सही URL डालें (जैसे https://...)।",
        "url_err": "पेज खोला नहीं जा सका: ",
        "url_notext": "इस पेज से आर्टिकल का टेक्स्ट नहीं निकल सका (पेज लॉगिन या पेवॉल के पीछे हो सकता है)।",
        "fetching": "आर्टिकल लाया जा रहा है...",
        "f_title": "शीर्षक",
        "preview": "निकाला गया टेक्स्ट (अंश)",
        "src_trusted": "🟢 यह वेबसाइट ({}) हमारी भरोसेमंद न्यूज़ स्रोतों की सूची में है।",
        "src_fc": "🔎 यह एक फैक्ट-चेकिंग वेबसाइट ({}) है।",
        "src_unknown": "🟡 यह वेबसाइट ({}) हमारी भरोसेमंद सूची में नहीं है। इसका मतलब फेक होना नहीं है, पर स्रोत को खुद परखें।",
        "claim_label": "वह बात लिखें जो आपने सुनी है",
        "claim_ph": "जैसे: कल से पूरे देश में सभी बैंक 10 दिन बंद रहेंगे",
        "claim_btn": "वेरिफाई करें",
        "searching": "वेब पर खोजा जा रहा है...",
        "search_err": "सर्च सेवा अभी उपलब्ध नहीं है। कुछ देर बाद फिर कोशिश करें।",
        "v_trusted": "✅ इस बात की चर्चा कई भरोसेमंद न्यूज़ स्रोतों में मिली। फिर भी नीचे के लेख पढ़ें, क्योंकि कई बार स्रोत किसी बात को झूठ साबित करने के लिए भी उसे छापते हैं।",
        "v_limited": "🟡 सिर्फ़ 1 भरोसेमंद स्रोत में इससे जुड़ी खबर मिली। सावधानी रखें।",
        "v_none": "⚠️ किसी भरोसेमंद न्यूज़ स्रोत में यह बात नहीं मिली। इसे अपुष्ट (unverified) मानें और आगे न फैलाएँ।",
        "v_fc": "🔎 फैक्ट-चेकर्स ने मिलती-जुलती बात पर लेख लिखे हैं। नीचे दिए लिंक ज़रूर पढ़ें।",
        "trusted_hdr": "भरोसेमंद न्यूज़ स्रोतों में मिले नतीजे",
        "fc_hdr": "फैक्ट-चेकिंग लेख",
        "google_hdr": "Google Fact Check के नतीजे",
        "rating": "रेटिंग",
        "claim_caveat": "यह टूल वेब सर्च के नतीजों को भरोसेमंद स्रोतों की सूची से मिलाता है। यह अंतिम सच नहीं बता सकता, इसलिए लिंक खोलकर खुद पढ़ें।",
        "no_results": "कोई नतीजा नहीं मिला।",
        "tech": "तकनीकी जानकारी",
    },
}

TRUSTED = [
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "thehindu.com", "indianexpress.com",
    "ndtv.com", "hindustantimes.com", "timesofindia.indiatimes.com", "economictimes.indiatimes.com",
    "livemint.com", "theprint.in", "scroll.in", "indiatoday.in", "news18.com", "deccanherald.com",
    "tribuneindia.com", "aajtak.in", "bhaskar.com", "jagran.com", "amarujala.com", "dw.com",
    "aljazeera.com", "nytimes.com", "theguardian.com", "washingtonpost.com", "cnn.com",
    "bloomberg.com", "pib.gov.in", "who.int", "thewire.in", "business-standard.com",
]
FACTCHECKERS = [
    "altnews.in", "boomlive.in", "factcheck.org", "snopes.com", "vishvasnews.com",
    "newschecker.in", "factly.in", "politifact.com", "factchecker.in", "afp.com",
    "factcheck.afp.com", "thequint.com", "dfrac.org", "logically.ai",
]

# ----------------------------------------------------------------------------
# Language state + helper
# ----------------------------------------------------------------------------
if "lang" not in st.session_state:
    st.session_state.lang = "en"


def t(key):
    return T[st.session_state.lang][key]


# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


model, vectorizer = load_artifacts()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def host_of(url):
    h = urlparse(url).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def in_list(url, domains):
    h = host_of(url)
    return any(h == d or h.endswith("." + d) for d in domains)


def to_english(text):
    """Model English par train hua hai, isliye Hindi/other text ko translate karte hain."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return text, "none"
    latin_ratio = sum(c.isascii() for c in letters) / len(letters)
    if latin_ratio >= 0.6:
        return text, "none"
    try:
        from deep_translator import GoogleTranslator

        out = GoogleTranslator(source="auto", target="en").translate(text[:4500])
        return (out or ""), "translated"
    except Exception:
        return text, "failed"


def classify(text):
    eng, status = to_english(text)
    if status == "failed":
        return None
    X = vectorizer.transform([eng])
    pred = int(model.predict(X)[0])
    score = float(model.decision_function(X)[0])
    conf = 1 / (1 + np.exp(-abs(score) * 2))
    return {"pred": pred, "score": score, "conf": conf, "translated": status == "translated"}


def show_model_result(res):
    if res is None:
        st.warning(t("tr_fail"))
        return
    if res["translated"]:
        st.info(t("translated"))
    (st.success if res["pred"] == 1 else st.error)(t("real") if res["pred"] == 1 else t("fake"))
    st.progress(float(res["conf"]))
    st.caption(f"{t('conf')}: {res['conf'] * 100:.1f}%  |  SVM score: {res['score']:.3f}")


def tokens(s):
    import re

    parts = re.split(r"[\s\.,;:!?\"'()\[\]{}\-–—|/]+", s.lower())
    return {p for p in parts if len(p) > 3}


def relevant(claim_tokens, text):
    if not claim_tokens:
        return True
    return len(claim_tokens & tokens(text)) / len(claim_tokens) >= 0.3


UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120 Safari/537.36"}


def short_query(claim):
    """Lambi baat ko search ke liye chhoti query (pehle 12 shabd) mein badalta hai."""
    return " ".join(claim.split()[:12])


def search_lang(claim):
    return "hi" if any("\u0900" <= c <= "\u097F" for c in claim) else "en"


def search_rss(query, lang):
    """Google News RSS: free, API key nahi chahiye."""
    import xml.etree.ElementTree as ET
    from urllib.parse import quote_plus

    hl, gl, ceid = ("hi", "IN", "IN:hi") if lang == "hi" else ("en-IN", "IN", "IN:en")
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl={hl}&gl={gl}&ceid={ceid}"
    r = requests.get(url, headers=UA, timeout=12)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).iter("item"):
        src = it.find("source")
        out.append({
            "title": it.findtext("title") or "",
            "url": it.findtext("link") or "",
            "source": (src.text if src is not None and src.text else ""),
            "dom": (src.get("url") if src is not None else "") or "",
            "body": "",
        })
    return out


@st.cache_data(ttl=900, show_spinner=False)
def web_search(query, lang):
    """Google News RSS + DuckDuckGo. Fail hone par exception (jo cache nahi hota)."""
    results, errors, ok = [], [], False
    for q in (query, query + " fact check"):
        try:
            results += search_rss(q, lang)
            ok = True
        except Exception as e:
            errors.append(f"GoogleNews: {e}")
    try:
        from ddgs import DDGS

        for r in DDGS().news(query, max_results=10):
            results.append({"title": r.get("title", ""), "url": r.get("url", ""),
                            "source": r.get("source", ""), "dom": r.get("url", ""),
                            "body": r.get("body", "")})
        ok = True
    except Exception as e:
        errors.append(f"DDG-news: {e}")
    try:
        from ddgs import DDGS

        for r in DDGS().text(query + " fact check", max_results=8):
            results.append({"title": r.get("title", ""), "url": r.get("href", ""),
                            "source": host_of(r.get("href", "")), "dom": r.get("href", ""),
                            "body": r.get("body", "")})
        ok = True
    except Exception as e:
        errors.append(f"DDG-text: {e}")
    if not ok:
        raise RuntimeError(" | ".join(errors)[:600])
    return results


def get_google_key():
    try:
        key = st.secrets.get("GOOGLE_FACTCHECK_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GOOGLE_FACTCHECK_API_KEY")


@st.cache_data(ttl=900, show_spinner=False)
def google_factcheck(query, key, lang):
    r = requests.get(
        "https://factchecktools.googleapis.com/v1alpha1/claims:search",
        params={"query": query, "key": key, "languageCode": lang, "pageSize": 5},
        timeout=10,
    )
    r.raise_for_status()
    return r.json().get("claims", [])


def fetch_article(url):
    import trafilatura

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/120 Safari/537.36"}
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    text = trafilatura.extract(r.content, include_comments=False, include_tables=False) or ""
    meta = trafilatura.extract_metadata(r.content)
    title = (meta.title if meta and meta.title else "") or ""
    return title, text


def link(item):
    title = (item["title"] or item["url"]).replace("[", "(").replace("]", ")")
    return f"- [{title}]({item['url']}) — {item['source'] or host_of(item['url'])}"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
c1, c2, c3 = st.columns([6, 1.3, 1.3])
with c2:
    if st.button("English", use_container_width=True,
                 type="primary" if st.session_state.lang == "en" else "secondary"):
        st.session_state.lang = "en"
        st.rerun()
with c3:
    if st.button("हिन्दी", use_container_width=True,
                 type="primary" if st.session_state.lang == "hi" else "secondary"):
        st.session_state.lang = "hi"
        st.rerun()

st.title(t("title"))
st.write(t("intro"))

tab_url, tab_claim = st.tabs([t("tab_url"), t("tab_claim")])

# ---- Tab 2: URL check ------------------------------------------------------
with tab_url:
    url_in = st.text_input(t("url_label"), placeholder="https://...", key="url_in")
    if st.button(t("url_btn"), type="primary", key="btn_url"):
        url = url_in.strip()
        if url and "://" not in url:
            url = "https://" + url
        parsed = urlparse(url)
        if not url or parsed.scheme not in ("http", "https") or not parsed.netloc:
            st.warning(t("url_bad"))
        else:
            try:
                with st.spinner(t("fetching")):
                    art_title, art_text = fetch_article(url)
            except Exception as e:
                st.error(t("url_err") + str(e)[:200])
                art_text = None
            if art_text is not None:
                if not art_text.strip():
                    st.warning(t("url_notext"))
                else:
                    host = host_of(url)
                    if in_list(url, TRUSTED):
                        st.success(t("src_trusted").format(host))
                    elif in_list(url, FACTCHECKERS):
                        st.info(t("src_fc").format(host))
                    else:
                        st.warning(t("src_unknown").format(host))
                    if art_title:
                        st.markdown(f"*{t('f_title')}:* {art_title}")
                    with st.expander(t("preview")):
                        st.write(art_text[:800] + ("..." if len(art_text) > 800 else ""))
                    show_model_result(classify(f"{art_title} {art_text}".strip()))

# ---- Tab 3: verify a rumor -------------------------------------------------
with tab_claim:
    claim = st.text_area(t("claim_label"), height=120, placeholder=t("claim_ph"), key="claim_in")
    if st.button(t("claim_btn"), type="primary", key="btn_claim"):
        claim = claim.strip()
        if not claim:
            st.warning(t("empty"))
        else:
            query, lang = short_query(claim), search_lang(claim)
            results, search_error, g_claims, g_key = [], None, [], get_google_key()
            with st.spinner(t("searching")):
                try:
                    results = web_search(query, lang)
                except Exception as e:
                    search_error = str(e)
                if g_key:
                    try:
                        g_claims = google_factcheck(query, g_key, lang)
                    except Exception:
                        g_claims = []

            if search_error and not g_claims:
                st.error(t("search_err"))
                with st.expander(t("tech")):
                    st.code(search_error)
            else:
                ctoks = tokens(query)
                trusted, factchecks, seen = [], [], set()
                for r in results:
                    if not r["url"] or r["url"] in seen:
                        continue
                    seen.add(r["url"])
                    if not relevant(ctoks, f"{r['title']} {r['body']}"):
                        continue
                    dom = r.get("dom") or r["url"]
                    if in_list(dom, FACTCHECKERS):
                        factchecks.append(r)
                    elif in_list(dom, TRUSTED):
                        trusted.append(r)

                if len(trusted) >= 2:
                    st.success(t("v_trusted"))
                elif len(trusted) == 1:
                    st.warning(t("v_limited"))
                else:
                    st.error(t("v_none"))
                if factchecks or g_claims:
                    st.info(t("v_fc"))

                if g_claims:
                    st.subheader(t("google_hdr"))
                    for c in g_claims:
                        for rv in c.get("claimReview", []):
                            st.markdown(
                                f"- *{t('rating')}: {rv.get('textualRating', '?')}* — "
                                f"[{rv.get('title') or c.get('text', '')[:80]}]({rv.get('url', '')}) "
                                f"— {rv.get('publisher', {}).get('name', '')}"
                            )
                if factchecks:
                    st.subheader(t("fc_hdr"))
                    st.markdown("\n".join(link(r) for r in factchecks[:6]))
                st.subheader(t("trusted_hdr"))
                if trusted:
                    st.markdown("\n".join(link(r) for r in trusted[:6]))
                else:
                    st.write(t("no_results"))
                st.caption(t("claim_caveat"))

st.divider()
st.caption(t("disclaimer"))
