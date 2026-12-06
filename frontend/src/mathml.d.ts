import type {DetailedHTMLProps,HTMLAttributes} from "react";

declare module "react" {
 namespace JSX {
  interface IntrinsicElements {
   math: DetailedHTMLProps<HTMLAttributes<HTMLElement>,HTMLElement> & {display?:"block"|"inline"};
   mtext: HTMLAttributes<HTMLElement>;
   mspace: HTMLAttributes<HTMLElement> & {width?:string};
   mi: HTMLAttributes<HTMLElement>;
   mo: HTMLAttributes<HTMLElement>;
   mn: HTMLAttributes<HTMLElement>;
   msub: HTMLAttributes<HTMLElement>;
   msup: HTMLAttributes<HTMLElement>;
   mfrac: HTMLAttributes<HTMLElement>;
  }
 }
}

