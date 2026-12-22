import { visit } from 'unist-util-visit';

/**
 * Entries open with "## Executive Summary" (it is what AGENTS.md and the daily
 * build ask for). Nobody reads a thing called that, so the page calls it what it is.
 */
export default function remarkShortVersion() {
  return (tree) => {
    visit(tree, 'heading', (node) => {
      const [only, more] = node.children;
      if (!more && only?.type === 'text' && /^executive summary$/i.test(only.value.trim())) {
        only.value = 'The short version';
      }
    });
  };
}
