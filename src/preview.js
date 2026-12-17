(page, mode, percent, remember) => {
    // Server sends escaped templates and a row for each integer slider value.
    // No audio, inference or network activity on a slider change.
    const tab = document.getElementById("audio-tab");
    const skip = {__type__: "update"};
    if (!page || String(page.revision) !== (tab.dataset.revision || "0")) {
        return remember ? [skip, skip, skip, skip] : [skip, skip];
    }
    const n = Math.min(100, Math.max(0, Math.round(percent)));
    const meta = {...page.meta};
    let html = page.base;
    if (mode === "weighted") {
        if (page.unavailable) {
            html = page.unavailable.html + page.tail;
            meta["融合規則"] = page.unavailable.fusion;
            meta["語音加權"] = {...page.unavailable.weighted, sense_weight:n / 100};
        } else {
            const [polarity, scores, label] = page.values[n];
            const choice = page.choices[polarity];
            html = choice.html.replaceAll("@SV@", n).replaceAll("@EV@", 100-n)
                .replaceAll("@SCORES@", label) + page.tail;
            meta["融合規則"] = choice.fusion;
            meta["語音加權"] = {sense_weight:n / 100, scores, polarity, fallback:"", fallback_code:""};
        }
    }
    if (remember) {
        remember(page.timing, meta, page, html);
        return [html, meta, page.panels, page.timing];
    }
    return [html, meta];
}
