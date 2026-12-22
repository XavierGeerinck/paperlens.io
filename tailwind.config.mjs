import typography from '@tailwindcss/typography';

/**
 * PaperLens — "playable" design system.
 *
 * Coloured paper for anything you can try, black for anything you read. The six
 * paper colours live in src/lib/topics.ts; this file bends Tailwind's stock
 * families onto them so the simulation components inherit the look without
 * being rewritten. Everything not listed here is defined in src/styles/global.css.
 */

const hex = (c) => [1, 3, 5].map((i) => Number.parseInt(c.slice(i, i + 2), 16));
const mix = (a, b, t) =>
  `#${hex(a).map((v, i) => Math.round(v + (hex(b)[i] - v) * t).toString(16).padStart(2, '0')).join('')}`;

/** a full scale around one paper colour, which sits at 400 */
const paper = (c) => ({
  50: mix(c, '#ffffff', 0.9),
  100: mix(c, '#ffffff', 0.76),
  200: mix(c, '#ffffff', 0.56),
  300: mix(c, '#ffffff', 0.3),
  400: c,
  500: mix(c, '#000000', 0.12),
  600: mix(c, '#000000', 0.32),
  700: mix(c, '#000000', 0.5),
  800: mix(c, '#000000', 0.66),
  900: mix(c, '#000000', 0.78),
  950: mix(c, '#000000', 0.88),
});

// ink → ground. Text steps (300–600) all clear 4.5:1 on black.
const neutral = {
  50: '#f7f6f2',
  100: '#edebe6', // --fg
  200: '#dad8d3', // --fg1
  300: '#c4c1ba',
  400: '#a8a49b', // --fg2
  500: '#918d84', // --fg4
  600: '#7d7970', // --gray
  700: '#3d3b36', // --bg3
  800: '#292824', // --bg2
  900: '#191815', // --bg1
  950: '#000000', // --bg0
};

const yellow = paper('#FFC400');
const orange = paper('#FF8438');
const green = paper('#4CC764');
const blue = paper('#4F93FF');
const aqua = paper('#5CCBEB');
const lilac = paper('#B79BFF');
const pink = paper('#FF7FB2');
const red = paper('#FF5C4D');

const ui = ['Special Gothic', 'system-ui', 'sans-serif'];

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{astro,html,js,mjs,jsx,md,mdx,svelte,ts,tsx,vue}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        // the simulations reach for `font-mono` on every label; labels are set in
        // the interface face, and real code uses `font-code`
        sans: ui,
        mono: ui,
        heading: ['SG Condensed', 'Arial Narrow', 'sans-serif'],
        sketch: ui,
        code: ['Geist Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      colors: {
        // semantic names (preferred for new code)
        bg0: neutral[950],
        bg0h: '#0d0c0a',
        bg1: neutral[900],
        bg2: neutral[800],
        bg3: neutral[700],
        ink: neutral[100],
        ink1: neutral[200],
        ink2: neutral[400],
        ink4: neutral[500],
        mute: neutral[600],
        onhue: '#000000',

        // hues, by role
        mint: green,
        amber: yellow,
        azure: blue,
        aqua,
        iris: lilac,
        magenta: pink,
        danger: red,

        // stock families, remapped so components stay on the palette
        slate: neutral,
        zinc: neutral,
        gray: neutral,
        neutral,
        stone: neutral,
        emerald: green,
        green,
        teal: aqua,
        lime: green,
        yellow,
        orange,
        blue,
        sky: aqua,
        cyan: aqua,
        indigo: lilac,
        violet: lilac,
        purple: lilac,
        fuchsia: pink,
        pink,
        rose: red,
        red,
      },
      borderRadius: { DEFAULT: '6px', sm: '4px', md: '6px', lg: '8px', xl: '10px', '2xl': '14px' },
      gridTemplateColumns: {
        16: 'repeat(16, minmax(0, 1fr))',
        32: 'repeat(32, minmax(0, 1fr))',
      },
    },
  },
  plugins: [typography],
};
