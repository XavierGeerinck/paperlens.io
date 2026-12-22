import mermaid from 'mermaid';

/** Diagrams follow the site palette. See src/styles/global.css. */
const palette = {
    bg0: '#000000',
    bg0h: '#0d0c0a',
    bg1: '#191815',
    bg2: '#292824',
    bg3: '#3d3b36',
    fg: '#edebe6',
    fg2: '#a8a49b',
    green: '#4cc764',
    blue: '#4f93ff',
    purple: '#b79bff',
    amber: '#ffc400',
};

mermaid.initialize({
    startOnLoad: false,
    theme: 'base',
    fontFamily: "'Special Gothic', system-ui, sans-serif",
    themeVariables: {
        darkMode: true,
        fontSize: '16px',
        background: palette.bg0h,

        primaryColor: palette.bg1,
        primaryTextColor: palette.fg,
        primaryBorderColor: palette.green,
        secondaryColor: palette.bg1,
        secondaryTextColor: palette.fg,
        secondaryBorderColor: palette.blue,
        tertiaryColor: palette.bg0,
        tertiaryTextColor: palette.fg2,
        tertiaryBorderColor: palette.bg3,

        lineColor: palette.fg2,
        textColor: palette.fg,
        mainBkg: palette.bg1,
        nodeBorder: palette.bg3,
        nodeTextColor: palette.fg,
        clusterBkg: palette.bg0,
        clusterBorder: palette.bg2,
        titleColor: palette.fg,
        edgeLabelBackground: palette.bg0h,

        // sequence / state / gantt accents
        actorBkg: palette.bg1,
        actorBorder: palette.green,
        actorTextColor: palette.fg,
        signalColor: palette.fg2,
        signalTextColor: palette.fg2,
        labelBoxBkgColor: palette.bg1,
        labelBoxBorderColor: palette.bg3,
        labelTextColor: palette.fg,
        noteBkgColor: palette.bg1,
        noteBorderColor: palette.amber,
        noteTextColor: palette.fg,
        altBackground: palette.bg0,
        errorBkgColor: palette.bg1,
        errorTextColor: palette.fg,

        pie1: palette.green,
        pie2: palette.blue,
        pie3: palette.amber,
        pie4: palette.purple,
    },
});

/** Labels are measured when a diagram is laid out, so the face has to be there first. */
export async function renderDiagrams() {
    await document.fonts.load("16px 'Special Gothic'");
    const diagrams = document.querySelectorAll('.mermaid-diagram:not(.mermaid-rendered)');

    diagrams.forEach((element, index) => {
        const diagram = element.getAttribute('data-diagram') || element.textContent;
        if (!diagram) return;

        const id = `mermaid-${index}-${Math.random().toString(36).slice(2, 11)}`;

        mermaid
            .render(id, diagram)
            .then(({ svg }) => {
                element.innerHTML = svg;
                // shrunk to fit, a wide diagram is a smudge; past a point it scrolls instead
                const drawn = element.querySelector('svg');
                if (drawn) drawn.style.minWidth = `${Math.round(drawn.viewBox.baseVal.width * 0.6)}px`;
                element.classList.add('mermaid-rendered');
            })
            .catch((error) => {
                console.error('Failed to render mermaid diagram:', error);
                element.innerHTML = `<p class="c-red">diagram error: ${error.message}</p>`;
                element.classList.add('mermaid-rendered');
            });
    });
}
