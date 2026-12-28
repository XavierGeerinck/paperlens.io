/**
 * Six topics, six paper colours.
 *
 * Category colours follow an entry everywhere, including its
 * plate, its line on the home page, its links, its social card. An entry names
 * its `topic` in the frontmatter; one that does not (an unattended build, an old
 * branch) is placed by its tags instead of failing the page.
 *
 * Imported by the build scripts as well as by Astro, so it stays free of both.
 */

export const TOPICS = {
  robots: {
    label: 'Robots and worlds',
    color: '#FFC400',
    image: '/covers/v-jepa-2.jpg',
    description: 'How machines learn from video, predict what will happen next and decide how to move.',
  },
  memory: {
    label: 'Memory and speed',
    color: '#4F93FF',
    image: '/covers/arigraph.jpg',
    description: 'How models remember more and spend less time retrieving what they need.',
  },
  reasoning: {
    label: 'Reasoning',
    color: '#4CC764',
    image: '/covers/daoql.jpg',
    description: 'How agents plan, check their answers and recover from mistakes.',
  },
  safety: {
    label: 'Security',
    color: '#FF7FB2',
    image: '/categories/security.jpg',
    description: 'How engineers detect hidden behaviour and protect private data.',
  },
  models: {
    label: 'Building models',
    color: '#B79BFF',
    image: '/covers/lejepa.jpg',
    description: 'How training choices shape what a model learns from text, images and tables.',
  },
  chips: {
    label: 'Chips and science',
    color: '#FF8438',
    image: '/categories/chips.jpg',
    description: 'From the machines that print chips to the scientific questions those chips help answer.',
  },
} as const;

export type Topic = keyof typeof TOPICS;
export const TOPIC_KEYS = Object.keys(TOPICS) as [Topic, ...Topic[]];

interface Described {
  title: string;
  tags: string[];
  topic?: string;
  claim?: string;
}

// first match wins, so the narrow topics are asked before the broad ones
const HINTS: [Topic, RegExp][] = [
  ['safety', /secur|safety|privacy|malware|attack|backdoor|jailbreak|cryptograph|interpretab|injection/i],
  ['chips', /lithograph|semiconductor|silicon|\bgpu\b|\bhbm|nvidia|genom|protein|biolog|quantum|physics/i],
  ['robots', /robot|world model|world action|jepa|vision-language-action|embod|camera|video generation/i],
  ['memory', /\bkv\b|cache|memory|long context|quantiz|decoding|state space|linear attention|latency/i],
  ['reasoning', /reason|agent|\bmath|verif|\brlvr|sampling|test-time|chain|decision|voice|speech|belief/i],
];

export function topicOf(entry: Described): Topic {
  if (entry.topic && entry.topic in TOPICS) return entry.topic as Topic;
  const text = `${entry.tags.join(' | ')} | ${entry.title}`;
  return HINTS.find(([, hint]) => hint.test(text))?.[0] ?? 'models';
}

/** the topic most of these entries belong to; ties go to the newest */
export function mainTopic(entries: Described[]): Topic {
  const topics = entries.map(topicOf);
  const count = (t: Topic) => topics.filter((other) => other === t).length;
  return topics.reduce((a, b) => (count(b) > count(a) ? b : a));
}

/** "Fermata: Robot Policies Know What to Do" is searched for as "Fermata" */
export function nameOf(title: string): string {
  return title.split(/:\s/)[0].trim();
}

/** The one plain sentence an entry is known by. Falls back to the hook in its title. */
export function claimOf(entry: Described): string {
  const hook = entry.title.split(/:\s/).slice(1).join(': ').trim();
  const claim = entry.claim?.trim() || (hook.split(/\s+/).length >= 3 ? hook : entry.title.trim());
  return /[.?!]$/.test(claim) ? claim : `${claim}.`;
}

/** frontmatter carries stray `$…$`; a plate sets plain text */
export const plain = (text: string) => text.replace(/\$([^$]+)\$/g, '$1');

export const minutes = (readTime: string) => Number.parseInt(readTime, 10) || 1;

export const longDate = (d: Date) =>
  d.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

export const shortDate = (d: Date) =>
  d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
