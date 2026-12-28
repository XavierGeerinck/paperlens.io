import { defineCollection, z } from 'astro:content';
import { TOPIC_KEYS } from '../lib/topics';

const ideasCollection = defineCollection({
  type: 'content',
  schema: z.object({
    title: z.string(),
    subtitle: z.string(),
    /** one plain sentence a stranger understands; the headline everywhere but search results */
    claim: z.string().optional(),
    /** decides the entry's colour; inferred from the tags when it is missing */
    topic: z.enum(TOPIC_KEYS).optional(),
    /** a hand-built opening moment from src/components/openers; most entries open on their simulation */
    opener: z.enum(['handover', 'squeeze', 'shuffle', 'planted']).optional(),
    date: z.coerce.date(),
    status: z.enum(['RESEARCH', 'CONCEPT', 'PROTOTYPE', 'ALPHA', 'ARCHIVED']),
    category: z.enum(['idea', 'paper', 'deep-dive', 'tutorial', 'concept']).default('idea'),
    impact: z.string(),
    readTime: z.string(),
    tags: z.array(z.string()),
    /** optional override; entries fall back to the card scripts/og.ts draws */
    coverImage: z.string().optional(),
    simulation: z.string().optional(),
    pdfUrl: z.string().optional(),
    githubUrl: z.string().optional(),
    webUrl: z.string().optional(),
    featured: z.boolean().default(false),
    announce: z.boolean().default(true),
  }),
});

export const collections = { ideas: ideasCollection };
