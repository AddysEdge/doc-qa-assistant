"use client";

import { Fragment, type ReactNode } from "react";
import { parseAnswer, tokenizeInline } from "../lib/citations/markdown";

interface AnswerViewProps {
  text: string;
  sourceIds: string[];
  onCite: (id: string) => void;
}

/**
 * Renders the answer's Markdown subset with React elements only; no raw HTML is injected. It uses
 * the validator's tokenizer, so a citation button appears exactly where the check found a
 * citation: never inside inline code, and still inside **bold** text.
 */
function Inline({ text, sourceIds, onCite }: AnswerViewProps): ReactNode {
  let bold = false;
  const nodes: ReactNode[] = [];
  tokenizeInline(text).forEach((token, i) => {
    if (token.kind === "code") {
      nodes.push(<code key={i}>{token.text}</code>);
    } else if (token.kind === "citation") {
      for (const id of token.ids) {
        nodes.push(
          sourceIds.includes(id) ? (
            <button
              key={`${i}-${id}`}
              type="button"
              className="cite"
              onClick={() => onCite(id)}
              aria-label={`Show source ${id}`}
            >
              {id}
            </button>
          ) : (
            <span key={`${i}-${id}`}>[{id}]</span>
          ),
        );
      }
    } else {
      // "**" toggles bold, even when a citation sits between the markers.
      token.text.split("**").forEach((piece, j) => {
        if (j > 0) bold = !bold;
        if (piece !== "") {
          nodes.push(
            bold ? (
              <strong key={`${i}-${j}`}>{piece}</strong>
            ) : (
              <Fragment key={`${i}-${j}`}>{piece}</Fragment>
            ),
          );
        }
      });
    }
  });
  return nodes;
}

export function AnswerView(props: AnswerViewProps) {
  return (
    <div className="answer-text">
      {parseAnswer(props.text).blocks.map((block, i) => {
        switch (block.kind) {
          case "code":
            return (
              <pre key={i}>
                <code>{block.text}</code>
              </pre>
            );
          case "list": {
            const items = block.items.map((item, j) => (
              <li key={j}>
                <Inline {...props} text={item} />
              </li>
            ));
            return block.ordered ? <ol key={i}>{items}</ol> : <ul key={i}>{items}</ul>;
          }
          case "heading":
            return (
              <p key={i} className="answer-heading">
                <Inline {...props} text={block.text} />
              </p>
            );
          case "paragraph":
            return (
              <p key={i}>
                <Inline {...props} text={block.text} />
              </p>
            );
        }
      })}
    </div>
  );
}
