<template>
  <div class="w-full">
    <div
      v-if="!items || items.length === 0"
      class="text-sm text-gray-400 italic p-[1.5rem] border border-dashed rounded-lg w-full text-center bg-slate-50"
    >

    </div>

    <div v-else class="w-full flex flex-col gap-[0.85rem]">
      <!-- Column Headers (Desktop / Medium+ Windows) -->
      <div class="hidden md:grid md:grid-cols-12 gap-[1rem] px-[1rem] py-[0.6rem] bg-slate-100 rounded-md text-xs font-bold text-slate-600 uppercase tracking-wider">
        <div class="col-span-5">Question (Model 1)</div>
        <div class="col-span-7">Answer (Model 2)</div>
      </div>

      <!-- 2-Column Side-by-Side Q&A Cards -->
      <div
        v-for="item in items"
        :key="item.id"
        class="w-full border rounded-lg bg-white shadow-xs transition-all hover:border-blue-300"
        style="padding: clamp(0.75rem, 1.5vw, 1.35rem);"
      >
        <!-- Top Metadata Header -->
        <div class="flex flex-wrap items-center gap-[0.5rem] mb-[0.75rem] pb-[0.5rem] border-b border-slate-100">
          <q-badge color="primary" :label="'#' + item.id" class="text-xs px-[0.5rem] py-[0.15rem]" />
          <span class="text-xs font-bold uppercase tracking-wide text-blue-700 whitespace-normal break-words">
            {{ item.concept }}
          </span>
        </div>

        <!-- Side-by-Side 2 Columns (Left: Question 5/12, Right: Answer 7/12) -->
        <div class="grid grid-cols-1 md:grid-cols-12 gap-[1rem] items-start w-full">
          <!-- Left Column: Question -->
          <div class="md:col-span-5 bg-blue-50/60 border-l-4 border-blue-500 p-[0.85rem] rounded-r text-sm font-medium text-slate-900 whitespace-normal break-words leading-relaxed">
            <span class="block text-xs font-bold uppercase text-blue-600 mb-[0.25rem]">Question</span>
            {{ item.question }}
          </div>

          <!-- Right Column: Answer -->
          <div class="md:col-span-7 bg-emerald-50/60 border-l-4 border-emerald-500 p-[0.85rem] rounded-r text-sm text-slate-800 whitespace-normal break-words leading-relaxed">
            <span class="block text-xs font-bold uppercase text-emerald-700 mb-[0.25rem]">Answer</span>
            {{ item.answer }}
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
export default {
  props: {
    items: {
      type: Array,
      default: () => [],
    },
  },
};
</script>
