-- Public feedback form: visitors may only INSERT. Nobody can read through the public API;
-- the owner reads entries in the Supabase dashboard (Table Editor > feedback).
create table public.feedback (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  kind text not null check (kind in ('complaint', 'idea', 'suggestion')),
  name text not null check (char_length(btrim(name)) between 2 and 80),
  phone text not null check (phone ~ '^\+?[0-9]{7,15}$'),
  message text not null check (char_length(btrim(message)) between 5 and 3000),
  status text not null default 'new' check (status in ('new', 'in progress', 'done'))
);
create index feedback_phone_created_idx on public.feedback (phone, created_at);

alter table public.feedback enable row level security;
revoke all on public.feedback from anon, authenticated;
grant insert (id, kind, name, phone, message) on public.feedback to anon;
create policy "visitors can submit" on public.feedback
  for insert to anon with check (status = 'new');

-- At most 5 entries per phone number per hour.
create schema if not exists private;
create function private.limit_feedback() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if (select count(*) from public.feedback
      where phone = new.phone and created_at > now() - interval '1 hour') >= 5 then
    raise exception 'too many messages' using errcode = 'P0001';
  end if;
  return new;
end $$;
revoke all on function private.limit_feedback() from public;
create trigger limit_feedback before insert on public.feedback
  for each row execute function private.limit_feedback();

-- Admin page: one secret link. Only the SHA-256 hash of its key is stored, never in this repository.
alter table public.feedback drop constraint feedback_kind_check;
alter table public.feedback add constraint feedback_kind_check
  check (kind in ('complaint', 'idea', 'suggestion', 'survey'));

create table private.admin_key (hash bytea primary key);
alter table private.admin_key enable row level security;
revoke all on private.admin_key from public, anon, authenticated;

create function private.check_admin(key text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  if not exists (select 1 from private.admin_key a
      where a.hash = sha256(convert_to(coalesce(key, ''), 'UTF8'))) then
    raise exception 'not allowed' using errcode = '28000';
  end if;
end $$;
revoke all on function private.check_admin(text) from public;

create function public.admin_feedback(key text) returns setof public.feedback
language plpgsql security definer set search_path = '' as $$
begin
  perform private.check_admin(key);
  return query select * from public.feedback order by created_at desc limit 1000;
end $$;

create function public.admin_set_status(key text, entry uuid, new_status text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform private.check_admin(key);
  update public.feedback set status = new_status where id = entry;
end $$;
revoke all on function public.admin_feedback(text), public.admin_set_status(text, uuid, text) from public, authenticated;
grant execute on function public.admin_feedback(text), public.admin_set_status(text, uuid, text) to anon;
