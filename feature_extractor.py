import re
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

# Urutan 63 fitur persis sesuai phishing_test_prepared.csv dan model .pkl Anda
FEATURE_COLS = [
    'URLLength', 'DomainLength', 'IsDomainIP', 'URLSimilarityIndex',
    'CharContinuationRate', 'TLDLegitimateProb', 'URLCharProb', 'TLDLength',
    'NoOfSubDomain', 'HasObfuscation', 'NoOfObfuscatedChar', 'ObfuscationRatio',
    'LetterRatioInURL', 'NoOfDegitsInURL', 'DegitRatioInURL', 'NoOfEqualsInURL',
    'NoOfQMarkInURL', 'NoOfAmpersandInURL', 'NoOfOtherSpecialCharsInURL',
    'SpacialCharRatioInURL', 'IsHTTPS', 'LineOfCode', 'LargestLineLength',
    'HasTitle', 'DomainTitleMatchScore', 'HasFavicon', 'Robots', 'IsResponsive',
    'NoOfURLRedirect', 'NoOfSelfRedirect', 'HasDescription', 'NoOfPopup',
    'NoOfiFrame', 'HasExternalFormSubmit', 'HasSocialNet', 'HasSubmitButton',
    'HasHiddenFields', 'HasPasswordField', 'Bank', 'Pay', 'Crypto',
    'HasCopyrightInfo', 'NoOfImage', 'NoOfCSS', 'NoOfJS', 'NoOfSelfRef',
    'NoOfEmptyRef', 'NoOfExternalRef', 'NumDotsInURL', 'NumHyphensInURL',
    'PathDepth', 'NumAtInURL', 'HasWWW', 'NumHyphensInDomain',
    'NumDigitsInDomain', 'SuspiciousKeywordCount', 'TitleLength',
    'ExternalRefRatio', 'EmptyRefRatio', 'ResourceCount', 'ResourcePerLine',
    'SensitiveCategoryCount', 'TLD_Freq'
]

KW_REGEX = re.compile(
    r'login|signin|verify|secure|account|update|bank|password|confirm|webscr|wallet'
)
IP_REGEX = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')

CHAR_FREQ = {
    'e': 0.127, 't': 0.091, 'a': 0.082, 'o': 0.075, 'i': 0.070, 'n': 0.067,
    's': 0.063, 'h': 0.061, 'r': 0.060, 'd': 0.043, 'l': 0.040, 'c': 0.028,
    'u': 0.028, 'm': 0.024, 'w': 0.024, 'f': 0.022, 'g': 0.020, 'y': 0.020,
    'p': 0.019, 'b': 0.015, 'v': 0.010, 'k': 0.008, 'j': 0.002, 'x': 0.002,
    'q': 0.001, 'z': 0.001
}


def normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', url):
        url = 'https://' + url
    parsed = urlparse(url)
    if parsed.path == '/' and not parsed.query and not parsed.fragment:
        url = url.rstrip('/')
    return url


def _char_continuation_rate(domain: str) -> float:
    if not domain:
        return 0.0
    max_alpha = max((len(m) for m in re.findall(r'[a-zA-Z]+', domain)), default=0)
    max_digit = max((len(m) for m in re.findall(r'\d+', domain)), default=0)
    max_spec = max((len(m) for m in re.findall(r'[^a-zA-Z0-9]+', domain)), default=0)
    return (max_alpha + max_digit + max_spec) / len(domain)


def _url_char_prob(url: str) -> float:
    if not url:
        return 0.0
    return sum(CHAR_FREQ.get(c.lower(), 0.005) for c in url) / len(url)


def extract_features_from_url(url: str, prep: dict, timeout: int = 8) -> tuple[pd.DataFrame, dict, str]:
    """Mengekstrak 63 fitur mentah lalu menerapkan log1p & StandardScaler dari preprocessing.pkl."""
    url = normalize_url(url)
    parsed = urlparse(url)
    domain = (parsed.hostname or '').lower()
    path = re.sub(r'^https?://[^/]+', '', url).rstrip('/')

    labels = domain.split('.') if domain else ['']
    tld = labels[-1] if len(labels) > 1 else ''
    sld = labels[-2] if len(labels) > 1 else labels[0]

    url_len = max(len(url), 1)
    dom_len = len(domain)
    is_ip = int(bool(IP_REGEX.match(domain)))
    num_sub = max(len(labels) - 2, 0)

    obf_chars = len(re.findall(r'%[0-9a-fA-F]{2}', url))
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    equals = url.count('=')
    qmarks = url.count('?')
    amps = url.count('&')
    other_spec = sum(
        not c.isalnum() and c not in ['=', '?', '&', ':', '/', '.'] for c in url
    )
    total_spec = sum(not c.isalnum() for c in url)

    tld_freq_map = prep['tld_freq']
    tld_freq_val = float(tld_freq_map.get(tld, 0.0))

    # Aproksimasi fitur statistik PhiUSIIL
    penalty = (
        min(len(path), 40) * 0.8
        + sum(c.isdigit() for c in domain) * 4.0
        + domain.count('-') * 4.0
        + len(KW_REGEX.findall(url.lower())) * 10.0
        + (25.0 if obf_chars > 0 else 0.0)
    )
    url_sim = float(np.clip(100.0 - penalty, 1.0, 100.0))

    # Ambil konten HTML halaman secara langsung
    html = ''
    status_msg = 'HTML berhasil diunduh'
    n_redirects = 0
    n_self_redirects = 0
    robots_found = 0

    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        html = resp.text or ''
        n_redirects = len(resp.history)
        n_self_redirects = sum(
            1 for r in resp.history if (urlparse(r.url).hostname or '').lower() == domain
        )
        try:
            r_rob = requests.get(f"{parsed.scheme}://{domain}/robots.txt", headers=headers, timeout=3)
            robots_found = int(r_rob.status_code == 200 and 'user-agent' in r_rob.text.lower())
        except Exception:
            robots_found = 0
    except Exception as e:
        status_msg = f'Gagal mengunduh HTML ({type(e).__name__}); fitur HTML diisi 0'

    soup = BeautifulSoup(html, 'html.parser')
    lines = html.splitlines()
    line_of_code = len(lines)
    largest_line = max((len(l) for l in lines), default=0)

    title_tag = soup.find('title')
    title_text = title_tag.get_text(strip=True) if title_tag else ''
    has_title = int(bool(title_text))
    title_len = len(title_text) if has_title else 0

    if has_title and sld:
        title_words = set(re.findall(r'[a-z0-9]+', title_text.lower()))
        dom_match = 100.0 if sld in title_words or sld in title_text.lower() else 0.0
    else:
        dom_match = 0.0

    has_favicon = int(bool(soup.find('link', rel=lambda x: x and 'icon' in ' '.join(x).lower())))
    is_responsive = int(bool(soup.find('meta', attrs={'name': re.compile(r'viewport', re.I)})))
    has_desc = int(bool(soup.find('meta', attrs={'name': re.compile(r'description', re.I)})))

    n_popup = len(re.findall(r'window\.open\s*\(', html, re.I))
    n_iframe = len(soup.find_all('iframe'))

    forms = soup.find_all('form')
    has_submit = int(bool(soup.find(['button', 'input'], attrs={'type': re.compile(r'submit', re.I)})))
    has_hidden = int(bool(soup.find('input', attrs={'type': re.compile(r'hidden', re.I)})))
    has_password = int(bool(soup.find('input', attrs={'type': re.compile(r'password', re.I)})))

    has_ext_form = 0
    for f in forms:
        act = (f.get('action') or '').strip()
        if act.startswith('http') and domain not in act.lower():
            has_ext_form = 1
            break

    html_low = html.lower()
    has_social = int(any(s in html_low for s in ['facebook.com', 'twitter.com', 'x.com', 'instagram.com', 'linkedin.com', 'youtube.com']))
    has_copyright = int('©' in html or '&copy;' in html_low or 'copyright' in html_low)

    bank_kw = int(bool(re.search(r'\bbank\b|\bbanking\b', html_low)))
    pay_kw = int(bool(re.search(r'\bpay\b|\bpayment\b|\bpaypal\b', html_low)))
    crypto_kw = int(bool(re.search(r'\bcrypto\b|\bbitcoin\b|\bwallet\b|\bethereum\b', html_low)))

    n_img = len(soup.find_all('img'))
    n_css = len(soup.find_all('link', rel=lambda x: x and 'stylesheet' in ' '.join(x).lower())) + len(soup.find_all('style'))
    n_js = len(soup.find_all('script'))

    self_ref = empty_ref = ext_ref = 0
    for a in soup.find_all('a', href=True):
        href = a['href'].strip()
        if not href or href in ['#', 'javascript:void(0)', 'javascript:;']:
            empty_ref += 1
        elif href.startswith('/') or domain in href.lower():
            self_ref += 1
        elif href.startswith('http'):
            ext_ref += 1

    tot_ref = self_ref + ext_ref + empty_ref
    res_count = n_img + n_css + n_js

    raw_feats = {
        'URLLength': len(url),
        'DomainLength': dom_len,
        'IsDomainIP': is_ip,
        'URLSimilarityIndex': url_sim,
        'CharContinuationRate': _char_continuation_rate(domain),
        'TLDLegitimateProb': tld_freq_val,
        'URLCharProb': _url_char_prob(url),
        'TLDLength': len(tld),
        'NoOfSubDomain': num_sub,
        'HasObfuscation': int(obf_chars > 0),
        'NoOfObfuscatedChar': obf_chars,
        'ObfuscationRatio': obf_chars / url_len,
        'LetterRatioInURL': letters / url_len,
        'NoOfDegitsInURL': digits,
        'DegitRatioInURL': digits / url_len,
        'NoOfEqualsInURL': equals,
        'NoOfQMarkInURL': qmarks,
        'NoOfAmpersandInURL': amps,
        'NoOfOtherSpecialCharsInURL': other_spec,
        'SpacialCharRatioInURL': total_spec / url_len,
        'IsHTTPS': int(parsed.scheme.lower() == 'https'),
        'LineOfCode': line_of_code,
        'LargestLineLength': largest_line,
        'HasTitle': has_title,
        'DomainTitleMatchScore': dom_match,
        'HasFavicon': has_favicon,
        'Robots': robots_found,
        'IsResponsive': is_responsive,
        'NoOfURLRedirect': n_redirects,
        'NoOfSelfRedirect': n_self_redirects,
        'HasDescription': has_desc,
        'NoOfPopup': n_popup,
        'NoOfiFrame': n_iframe,
        'HasExternalFormSubmit': has_ext_form,
        'HasSocialNet': has_social,
        'HasSubmitButton': has_submit,
        'HasHiddenFields': has_hidden,
        'HasPasswordField': has_password,
        'Bank': bank_kw,
        'Pay': pay_kw,
        'Crypto': crypto_kw,
        'HasCopyrightInfo': has_copyright,
        'NoOfImage': n_img,
        'NoOfCSS': n_css,
        'NoOfJS': n_js,
        'NoOfSelfRef': self_ref,
        'NoOfEmptyRef': empty_ref,
        'NoOfExternalRef': ext_ref,
        'NumDotsInURL': url.count('.'),
        'NumHyphensInURL': url.count('-'),
        'PathDepth': len([p for p in path.split('/') if p]),
        'NumAtInURL': url.count('@'),
        'HasWWW': int(domain.startswith('www.')),
        'NumHyphensInDomain': domain.count('-'),
        'NumDigitsInDomain': sum(c.isdigit() for c in domain),
        'SuspiciousKeywordCount': len(KW_REGEX.findall(url.lower())),
        'TitleLength': title_len,
        'ExternalRefRatio': ext_ref / (tot_ref + 1),
        'EmptyRefRatio': empty_ref / (tot_ref + 1),
        'ResourceCount': res_count,
        'ResourcePerLine': res_count / (line_of_code + 1),
        'SensitiveCategoryCount': bank_kw + pay_kw + crypto_kw,
        'TLD_Freq': tld_freq_val,
    }

    df_X = pd.DataFrame([raw_feats])[FEATURE_COLS].astype('float64')

    # Terapkan transformasi log1p & StandardScaler persis dari preprocessing.pkl Anda
    log_cols = [c for c in prep['log_cols'] if c in df_X.columns]
    scale_cols = [c for c in prep['scale_cols'] if c in df_X.columns]

    df_X[log_cols] = np.log1p(np.maximum(df_X[log_cols], 0))
    df_X[scale_cols] = prep['scaler'].transform(df_X[scale_cols])

    return df_X.astype('float32'), raw_feats, status_msg